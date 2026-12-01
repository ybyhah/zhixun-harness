"""Small public training replay and evaluation-only anchors for old phases."""
from dataclasses import dataclass
import json
from pathlib import Path
import zipfile

from baselines.model import Model
import numpy as np

from stage_gate import primary_metric


MAX_WINDOWS = 8
TRAIN_ROWS = 640
CHECK_ROWS = 256
MAX_STATE_BYTES = 8 * 1024 * 1024


@dataclass
class Window:
    stage: str
    validation_sha: str
    train_sha: str
    artifact_id: str
    score: float
    train_ids: list
    x_train: np.ndarray
    y_train: np.ndarray
    x_check: np.ndarray
    y_check: np.ndarray


def _sample(data, count, *, balance=False):
    rng = np.random.default_rng(int(data["sha256"].split(":")[-1][:16], 16))
    count = min(count, 120000 // data["x"].shape[1])
    labels = data["y"]
    probabilities = None
    if balance and len(labels) > count:
        weights = 1. / np.sqrt(np.bincount(labels)[labels])
        probabilities = weights / weights.sum()
    rows = np.sort(rng.choice(len(labels), min(count, len(labels)), replace=False, p=probabilities))
    return rows, data["x"][rows].astype(np.float32), data["y"][rows]


def _load_window(meta, arrays, index, width):
    values = [arrays[f"window{index}_{key}"] for key in ("train_x", "train_y", "check_x", "check_y")]
    xo, yo, xc, yc = values
    if (xo.ndim != 2 or xc.ndim != 2 or xo.shape[1] != width or xc.shape[1] != width
            or len(xo) > TRAIN_ROWS or len(xc) > CHECK_ROWS
            or yo.shape != (len(xo),) or yc.shape != (len(xc),)
            or len(meta["train_ids"]) != len(xo)
            or not all(np.isfinite(a).all() for a in values)):
        raise ValueError("invalid replay window")
    return Window(meta["stage"], meta["validation_sha"], meta["train_sha"], meta["artifact_id"],
                  float(meta["score"]), meta["train_ids"], *values)


def load(state_path, run_id, dataset, width):
    if not state_path:
        return []
    path = Path(state_path) / "rehearsal.npz"
    try:
        if not path.is_file() or path.is_symlink() or path.stat().st_size > MAX_STATE_BYTES:
            return []
        with zipfile.ZipFile(path) as archive:
            entries = archive.infolist()
            if len(entries) > MAX_WINDOWS * 4 + 1 or sum(x.file_size for x in entries) > 32 * 1024 * 1024:
                return []
        with np.load(path, allow_pickle=False) as arrays:
            meta = json.loads(str(arrays["metadata"]))
            if meta["run_id"] != run_id or meta["dataset_key"] != dataset or len(meta["windows"]) > MAX_WINDOWS:
                return []
            return [_load_window(item, arrays, i, width) for i, item in enumerate(meta["windows"])]
    except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile):
        return []


def save(path, windows, run_id, dataset):
    rows, arrays = [], {}
    for i, window in enumerate(windows):
        rows.append({"stage": window.stage, "validation_sha": window.validation_sha,
                     "train_sha": window.train_sha, "artifact_id": window.artifact_id,
                     "score": window.score, "train_ids": window.train_ids})
        values = (window.x_train, window.y_train, window.x_check, window.y_check)
        arrays.update({f"window{i}_{key}": value for key, value in
                       zip(("train_x", "train_y", "check_x", "check_y"), values, strict=True)})
    arrays["metadata"] = np.array(json.dumps({"run_id": run_id, "dataset_key": dataset, "windows": rows},
                                            separators=(",", ":"), allow_nan=False))
    np.savez_compressed(path, **arrays)


def past(windows, stage, train_sha, validation_sha):
    return [item for item in windows
            if item.stage != stage and item.train_sha != train_sha and item.validation_sha != validation_sha]


def updated(windows, stage, train, validation, selected, model: Model, metric):
    for item in windows:
        if (item.validation_sha == validation["sha256"] and item.train_sha == train["sha256"]
                and item.artifact_id == selected):
            return windows
    rows, xt, yt = _sample(train, TRAIN_ROWS, balance=model.meta["task"] == "classification")
    _, xc, yc = _sample(validation, CHECK_ROWS)
    score = primary_metric(metric, model.predict(xc), yc, len(model.meta["classes"]))
    window = Window(stage, validation["sha256"], train["sha256"], selected, score,
                    [train["ids"][i] for i in rows], xt, yt, xc, yc)
    others = [item for item in windows
              if item.stage != stage and item.validation_sha != window.validation_sha]
    return [*others, window][-MAX_WINDOWS:]


def training_rows(train, validation, windows):
    """Replay prior released training rows without reusing validation IDs."""
    x, y = train["x"], train["y"]
    if not windows:
        return x, y, np.zeros(len(y), dtype=bool)
    disallowed = set(validation["ids"])
    current = {identity: i for i, identity in enumerate(train.get("ids", ()))}
    seen = set()
    parts_x, parts_y = [x], [y]
    for item in windows:
        take = []
        for index, (identity, row) in enumerate(zip(item.train_ids, item.x_train, strict=True)):
            if identity in disallowed:
                continue
            original = current.get(identity)
            if original is not None and np.array_equal(row, x[original].astype(np.float32)):
                continue
            key = (identity, row.tobytes())
            if key not in seen:
                take.append(index)
                seen.add(key)
        if take:
            parts_x.append(item.x_train[take])
            parts_y.append(item.y_train[take])
    new_y = np.concatenate(parts_y) if len(parts_y) > 1 else y
    new_x = np.concatenate(parts_x) if len(parts_x) > 1 else x
    return new_x, new_y, np.arange(len(new_y)) >= len(y)


def learning_examples(model, train, validation, windows, *, share=.40):
    x, y, old = training_rows(train, validation, windows if share > 0 else ())
    if not old.any():
        return model.normalized(x), y, None
    weights = np.ones(len(y), dtype=np.float64)
    weights[old] = min(1.6, share * (~old).sum() / old.sum())
    return model.normalized(x), y, weights


def retention_points(model, windows, metric, direction):
    return retention_points_for_predictions(
        windows, (model.predict(item.x_check) for item in windows),
        metric, direction, len(model.meta["classes"]))


def retention_points_for_predictions(windows, predictions, metric, direction, classes):
    if not windows:
        return 5.0
    scores = []
    for item, predicted in zip(windows, predictions, strict=True):
        observed = primary_metric(metric, predicted, item.y_check, classes)
        num, den = (observed, item.score) if direction == "higher" else (item.score, observed)
        ratio = num / den if den else 1.0
        scores.append(5 * min(1.0, ratio / .95))
    return float(np.mean(scores))


def regression_blend_limit(windows, original, baseline, change):
    """Largest blend that preserves the sampled historical RMSE allowance."""
    limit = 1.
    offset = 0
    for window in windows:
        end = offset + len(window.y_check)
        old_error = original[offset:end] - window.y_check
        start_error = baseline[offset:end] - window.y_check
        update = change[offset:end]
        offset = end
        target = max(float(np.mean(old_error ** 2)), (window.score / .95) ** 2)
        room = target - float(np.mean(start_error ** 2))
        if room < -1e-8:
            return 0.
        quadratic = float(np.mean(update * update))
        slope = float(2 * np.mean(start_error * update))
        if quadratic + slope <= room:
            continue
        if quadratic < 1e-12:
            limit = min(limit, max(0., room) / max(1e-12, slope))
        else:
            discriminant = np.sqrt(slope * slope + 4. * quadratic * max(0., room))
            root = (2. * max(0., room) / (slope + discriminant)
                    if slope > 0 else (discriminant - slope) / (2. * quadratic))
            limit = min(limit, root)
    return max(0., min(1., limit))


def constrained_regression_weights(windows, old_prediction, old_corrections,
                                   training_error, training_corrections):
    """Optimize training RMSE while protecting the old validation anchors."""
    from scipy.optimize import minimize

    width = training_corrections.shape[1]
    variance = max(1., float(np.mean(training_error ** 2)))
    matrix = training_corrections.T @ training_corrections / (len(training_error) * variance)
    bias = training_corrections.T @ training_error / (len(training_error) * variance)
    grammars, slopes, margins = [], [], []
    offset = 0
    for window in windows:
        end = offset + len(window.y_check)
        error = old_prediction[offset:end] - window.y_check
        basis = old_corrections[offset:end]
        offset = end
        observed = float(np.mean(error ** 2))
        ceiling = max(observed, (window.score / .95) ** 2)
        scale = max(1., ceiling) * len(error)
        grammars.append(basis.T @ basis / scale)
        slopes.append(2. * basis.T @ error / scale)
        margins.append((ceiling - observed) / max(1., ceiling))
    grammars, slopes, margins = map(np.asarray, (grammars, slopes, margins))

    def feasible(weights):
        increase = (grammars @ weights) @ weights + slopes @ weights
        return np.r_[1. - weights.sum(), margins - increase]

    result = minimize(
        lambda w: float(w @ matrix @ w + 2. * bias @ w),
        np.zeros(width),
        jac=lambda w: 2. * (matrix @ w + bias),
        method="SLSQP", bounds=[(0., 1.)] * width,
        constraints=[{"type": "ineq", "fun": feasible}],
        options={"maxiter": 40, "ftol": 1e-8},
    )
    if not result.success or np.any(feasible(result.x) < -1e-7):
        return None
    weights = .993 * np.clip(result.x, 0., 1.)
    return weights if np.count_nonzero(weights > .02) >= 2 else None
