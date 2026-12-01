"""Compact covariance and class corrections fitted to released training rows."""
import math
import time

import numpy as np

MAX_BANKS = 2
MAX_AXES = 12


def _numbers(values):
    return isinstance(values, list) and all(type(x) in (float, int) and math.isfinite(x) for x in values)


def validate_banks(banks, width, task):
    if task != "regression" or not isinstance(banks, list) or len(banks) > MAX_BANKS:
        raise ValueError("invalid projection residuals")
    for bank in banks:
        if not isinstance(bank, dict) or set(bank) != {"center", "axes", "weights"}:
            raise ValueError("invalid projection residual")
        center, axes, weights = (bank[name] for name in ("center", "axes", "weights"))
        if not _numbers(center) or len(center) != width or not isinstance(axes, list) or len(axes) != width:
            raise ValueError("invalid projection residual dimensions")
        n = len(axes[0]) if isinstance(axes[0], list) else 0
        if (not 2 <= n <= MAX_AXES or any(not _numbers(row) or len(row) != n for row in axes)
                or not _numbers(weights) or len(weights) != n * (n + 1) // 2):
            raise ValueError("invalid projection residual coefficients")


def prepare_bank(bank):
    center, axes, weights = (np.asarray(bank[key], dtype=np.float64)
                             for key in ("center", "axes", "weights"))
    return center, axes, np.triu_indices(axes.shape[1]), weights


def projection_columns(x, center, axes, pairs):
    projected = np.clip((x - center) @ axes, -3.4, 3.4)
    return projected[:, pairs[0]] * projected[:, pairs[1]]


def validate_local_banks(banks, width, hidden, task):
    if task != "regression" or not isinstance(banks, list) or len(banks) > MAX_BANKS:
        raise ValueError("invalid local residuals")
    required = {"center", "axes", "weights", "linear", "head", "bias", "radius"}
    for bank in banks:
        if not isinstance(bank, dict) or set(bank) != required:
            raise ValueError("invalid local residual")
        validate_banks([{k: bank[k] for k in ("center", "axes", "weights")}], width, task)
        linear, head = bank["linear"], bank["head"]
        if (not _numbers(linear) or len(linear) != width or not _numbers(head) or len(head) != hidden
                or not _numbers([bank["bias"], bank["radius"]]) or bank["radius"] <= 0):
            raise ValueError("invalid local residual coefficients")


def prepare_local_bank(bank):
    return (*prepare_bank(bank), np.asarray(bank["linear"]), np.asarray(bank["head"]),
            bank["bias"], bank["radius"])


def evaluate_local_bank(x, hidden, bank):
    center, axes, pairs, weights, linear, head, bias, radius = bank
    raw = (x - center) @ axes
    bounded = np.clip(raw, -3.4, 3.4)
    local = np.sqrt(np.mean(raw ** 2, axis=1)) / radius
    extra = np.maximum(local - 1., 0.)
    support = .18 + .82 / (1. + 7.0 * extra ** 2)
    prediction = x @ linear + hidden @ head + bias
    prediction += (bounded[:, pairs[0]] * bounded[:, pairs[1]]) @ weights
    return support * prediction


def _new_projection(x, weights):
    stable = np.clip(x, -4.5, 4.5)
    center = np.average(stable, weights=weights, axis=0)
    central = stable - center
    covariance = (central.T * weights) @ central / weights.sum()
    evals, rotation = np.linalg.eigh(covariance)
    if evals[-1] < 1e-7:
        return None
    cap = min(MAX_AXES, x.shape[1], max(3, int(np.sqrt(len(x)) / 1.7)))
    keep = min(cap, max(2, int(np.count_nonzero(evals > .075 * evals[-1]))))
    axes = rotation[:, -keep:] / np.sqrt(np.maximum(evals[-keep:], .13 * evals[-1]))
    return {"center": center.tolist(), "axes": axes.tolist(),
            "weights": [0.] * (keep * (keep + 1) // 2)}


def fit_regression(parent, x, y, sample_weight, profile, deadline, *, strength=1.):
    """Fit a quadratic correction along stable shared sensor axes."""
    if x.shape[1] < 2 or x.shape[1] > 96 or len(x) < 65 or time.monotonic() >= deadline:
        return None
    weights = np.ones(len(x)) if sample_weight is None else sample_weight.copy()
    old = parent.meta.get("projection_residuals", [])
    bank = _new_projection(x, weights) if len(old) < MAX_BANKS else old[-1]
    if bank is None:
        return None
    replacing = len(old) >= MAX_BANKS
    center, axes, indices, previous = prepare_bank(bank)
    columns = projection_columns(x, center, axes, indices)
    parent_hidden, logits = parent.forward(x)
    error = (y - parent.meta["target_mean"]) / parent.meta["target_scale"] - logits[:, 0]
    features = np.column_stack((np.ones(len(x)), parent_hidden, x, columns))
    hidden_width = parent_hidden.shape[1]
    # Shared raw features remain useful even when the covariance shifts.
    regularizer = np.full(features.shape[1], .045)
    regularizer[0] = .004
    regularizer[hidden_width + 1:hidden_width + 1 + x.shape[1]] = .030
    regularizer[-columns.shape[1]:] = .043 if len(x) < 500 else .022
    regularizer *= strength
    weights *= np.where(y <= np.quantile(y, .30), 1.10 if profile == "B" else 1.32, 1.0)
    solution = np.zeros(features.shape[1])
    for _ in range(2):
        if time.monotonic() >= deadline:
            break
        remainder = error - features @ solution
        scale = max(.32, float(np.median(np.abs(remainder))) * 2.8)
        emphasis = weights * np.minimum(1., scale / np.maximum(np.abs(remainder), 1e-9))
        if profile == "C":
            emphasis *= 1. + .54 * (remainder < 0)
        design = features.T * emphasis
        matrix = design @ features
        matrix.flat[::len(regularizer) + 1] += regularizer * emphasis.sum()
        solution = np.linalg.solve(matrix, design @ error)
    raw = slice(hidden_width + 1, hidden_width + 1 + x.shape[1])
    return {
        "intercept": solution[0], "hidden": solution[1:hidden_width + 1],
        "linear": solution[raw], "quadratic": solution[raw.stop:],
        "bank": bank, "previous": previous, "replacing": replacing,
        "radius": max(.65, float(np.quantile(np.sqrt(np.mean(((x - center) @ axes) ** 2, axis=1)), .84))),
        "train_delta": features @ solution, "train_error": error,
    }


def install_regression(model, parent, correction, fraction):
    model.params["b2"] = parent.params["b2"] + fraction * correction["intercept"]
    model.params["w2"] = parent.params["w2"] + fraction * correction["hidden"][:, None]
    prior_linear = parent.meta.get("linear_residual", np.zeros(len(parent.meta["paths"])))
    model.meta["linear_residual"] = (prior_linear + fraction * correction["linear"]).tolist()
    bank = {**correction["bank"],
            "weights": (correction["previous"] + fraction * correction["quadratic"]).tolist()}
    older = parent.meta.get("projection_residuals", [])
    if correction["replacing"]:
        older = older[:-1]
    model.meta["projection_residuals"] = [*older, bank]


def install_local(model, parent, correction, fraction):
    older = parent.meta.get("local_projection_residuals", [])
    if len(older) >= MAX_BANKS:
        return False
    bank = {**correction["bank"],
            "weights": (fraction * correction["quadratic"]).tolist(),
            "linear": (fraction * correction["linear"]).tolist(),
            "head": (fraction * correction["hidden"]).tolist(),
            "bias": float(fraction * correction["intercept"]), "radius": correction["radius"]}
    model.meta["local_projection_residuals"] = [*older, bank]
    return True


def fit_discriminant(parent, x, y, weights, *, regularization):
    """Fit a shrinkage discriminant, retaining the incumbent logit's scale."""
    classes = len(parent.meta["classes"])
    if x.shape[1] > 256 or len(x) < 12 * classes:
        return None
    w = np.ones(len(y)) if weights is None else weights
    x = np.clip(x, -5., 5.)
    group = [y == k for k in range(classes)]
    if min(int(part.sum()) for part in group) < 12:
        return None
    centers = np.asarray([np.average(x[part], weights=w[part], axis=0) for part in group])
    resid = x - centers[y]
    pooled = (resid.T * w) @ resid / np.sum(w)
    covariance = (1 - regularization) * pooled
    covariance.flat[::len(covariance) + 1] += regularization * np.diag(pooled) + .014
    affine = np.linalg.solve(covariance, centers.T)
    bias = -.5 * np.sum(centers.T * affine, axis=0)
    prediction = x @ affine + bias
    _, previous = parent.forward(x)
    scale = np.clip(np.median(previous.std(axis=1)) / max(np.median(prediction.std(axis=1)), .1), .25, 2.5)
    return affine * scale, bias * scale
