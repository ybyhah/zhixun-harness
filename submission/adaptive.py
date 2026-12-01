"""Fit a small number of CPU candidates around the platform's parent checkpoint."""
import copy
from dataclasses import dataclass
import time

from baselines.learned_head import LearnedHead
from baselines.model import MAX_SCOPES, Model
from baselines.interactions import design as interaction_design, select_pairs
from baselines.leaf_fit import fit_trees
from baselines.projection import fit_discriminant, fit_regression, install_local, install_regression
import numpy as np

from rehearsal import (
    constrained_regression_weights, learning_examples, regression_blend_limit, retention_points,
    retention_points_for_predictions,
)
from stage_gate import StageGate
from supervised import (
    fit_active_spectral, fit_condition_forest, fit_response_router, fit_router, fit_spectral_ridge, fitted_heads,
    has_bearing_support, install, output_calibration, prior_calibration,
)


@dataclass(frozen=True)
class Recipe:
    arm: str
    epochs: int
    lr: float
    experimental: bool = False


@dataclass
class Candidate:
    model: Model
    score: object
    recipe: Recipe
    blend: float
    retention: float
    measurement: tuple


def stage_data(rnd, parent, deadline):
    from baselines.data import read_dataset

    task, paths, classes = (parent.meta[key] for key in ("task", "paths", "classes"))
    train = read_dataset(rnd.data.train_path, task, classes, paths, deadline=deadline)
    validation = read_dataset(rnd.data.validation_path, task, classes, paths, deadline=deadline)
    if set(train["ids"]).intersection(validation["ids"]):
        raise ValueError("training and validation sample IDs overlap")
    return train, validation


def menus(profile, drift):
    if profile == "A":
        return ("logistic", "balanced", "adam", "discriminant") if drift else ("adam", "logistic", "balanced", "discriminant")
    if profile == "B":
        return ("ridge", "interactions", "adam", "projection") if drift else ("adam", "ridge", "interactions", "projection")
    return ("asymmetric", "interactions", "adam", "projection") if drift else ("adam", "asymmetric", "interactions", "projection")


def recipes(profile, arm, epochs, lr, history, parent_id, train_sha, *, explore):
    limits = {"A": (5, .012), "B": (3, .006), "C": (2, .005)}
    max_epochs, max_lr = limits[profile]
    available = menus(profile, False)
    if arm not in available:
        arm = available[0] if profile == "A" else available[1]
    lr = round(min(max_lr, max(.00015, lr)), 6)
    epochs = min(max_epochs, max(1, epochs))
    if arm in ("ridge", "asymmetric", "logistic", "interactions", "projection", "discriminant"):
        epochs = 1
    tried = set()
    for item in history[-4:]:
        cfg = item.get("configuration") or {}
        if cfg.get("parent_artifact_id") == parent_id and cfg.get("train_sha256") == train_sha:
            for entry in cfg.get("attempts", []):
                tried.add((entry.get("arm"), entry.get("epochs"), entry.get("learning_rate")))
    primary = Recipe(arm, epochs, lr)
    if profile in ("B", "C") and arm in ("ridge", "asymmetric"):
        other = "interactions"
    elif arm == "interactions":
        other = "ridge" if profile == "B" else "asymmetric"
    else:
        other = next(value for value in available if value != arm)
    secondary_lr = min(max_lr, round(lr * 1.5, 6)) if profile == "A" else lr
    alternatives = [
        primary,
        Recipe(other, min(epochs, 3 if profile == "A" else 2)
               if other in ("adam", "balanced") else 1, secondary_lr),
        Recipe(arm, epochs, round(lr * .5, 6)),
        Recipe(other, 1, round(min(max_lr, lr * 1.5), 6)),
        Recipe(arm, epochs, round(min(max_lr, lr * 1.75), 6)),
    ]
    if profile == "A" and arm != "balanced":
        alternatives.append(Recipe("balanced", min(2, epochs), lr))
    untried = [item for item in dict.fromkeys(alternatives)
               if (item.arm, item.epochs, item.lr) not in tried]
    return (untried or [primary])[:2 if explore else 1]


def reset_adam(model, keys):
    # Keep global steps for compatible checkpoints, but remove moments for
    # weights recalculated by the closed-form fit.
    for key in keys:
        model.first[key].fill(0)
        model.second[key].fill(0)


def replay_head(parent, x, y, recipe, profile, sample_weight, *, cold_start):
    """Learn a regularized correction to the incumbent in normalized target units."""
    model = copy.deepcopy(parent)
    hidden, prior = parent.forward(x)
    target = (y - parent.meta["target_mean"]) / parent.meta["target_scale"]
    prior = prior[:, 0]
    inputs = (x, np.abs(x)) if profile == "B" else (x,)
    pairs = []
    if recipe.arm == "interactions":
        current_pairs = [(i, j) for i, j, _ in parent.meta.get("sensor_interactions", [])]
        pairs = select_pairs(x, target - prior, current_pairs)
        if pairs:
            inputs = (*inputs, interaction_design(x, np.asarray(pairs, dtype=np.intp)))
    features = np.column_stack((np.ones(len(y)), hidden, *inputs))
    penalty = np.full(features.shape[1], .025)
    penalty[0] = .003
    penalty[1 + hidden.shape[1]:] = .06
    if profile == "B":
        # A penalized slope change at the baseline center captures nonlinear
        # deterioration without growing the MLP or fitting individual samples.
        offset = 1 + hidden.shape[1] + x.shape[1]
        penalty[offset:offset+x.shape[1]] = .09
    if pairs:
        penalty[-len(pairs):] = .18
    penalty *= np.clip(.003 / recipe.lr, .45, 5.0)
    if cold_start:
        penalty *= .42
    # Balanced by life range so the many long-lifetime observations do not
    # overwhelm the short-lifetime residuals.
    short = y <= np.quantile(y, .30)
    weights = np.where(short, 1.2 if profile == "B" else 1.5, 1.0)
    if sample_weight is not None:
        weights *= sample_weight
    error = target - prior
    coefficients = np.zeros(features.shape[1])
    for _ in range(2):
        remaining = error - features @ coefficients
        # A single large residual should not set the regression intercept.
        scale = max(.5, 2.5 * float(np.median(np.abs(remaining))))
        robust = np.minimum(1.0, scale / np.maximum(np.abs(remaining), 1e-9))
        adjusted = weights * robust
        if profile == "C":
            # Optimize a risk-sensitive surrogate without an exponential
            # gradient. The actual NASA loss is evaluated on validation.
            risk_strength = .65 if cold_start else 1.
            adjusted *= np.where(remaining < 0, 1 + .65 * risk_strength, 1.0)
            adjusted *= 1.0 + .6 * risk_strength * np.minimum(np.maximum(-remaining, 0), 2.0)
        weighted = features.T * adjusted
        gram = weighted @ features
        gram.flat[:: len(penalty) + 1] += penalty * adjusted.sum()
        coefficients = np.linalg.solve(gram, weighted @ error)
    reset_adam(model, ("w2", "b2"))
    # Reuse the full correction to report the training loss of each strength.
    return model, coefficients, pairs, (error, features @ coefficients)


def apply_head(model, parent, coefficients, pairs, strength, profile):
    hidden = parent.meta["hidden"]
    model.params["b2"] = parent.params["b2"] + strength * coefficients[0]
    model.params["w2"] = parent.params["w2"] + strength * coefficients[1:1 + hidden, None]
    width = len(parent.meta["paths"])
    offset = 1 + hidden
    fields = ("linear_residual", "absolute_residual") if profile == "B" else ("linear_residual",)
    for key in fields:
        correction = coefficients[offset:offset + width]
        if not correction.size:
            break
        prior = parent.meta.get(key, np.zeros(width))
        model.meta[key] = (prior + strength * correction).tolist()
        offset += width
    if pairs:
        previous = {(i, j): weight for i, j, weight in parent.meta.get("sensor_interactions", [])}
        model.meta["sensor_interactions"] = [
            [i, j, float(previous.get((i, j), 0.) + strength * coef)]
            for (i, j), coef in zip(pairs, coefficients[offset:], strict=True)]


def fit_class_residual(parent, x, y, recipe, sample_weights, deadline):
    _, base = parent.forward(x)
    design = np.column_stack((x, np.ones(len(x))))
    coef = np.zeros((design.shape[1], base.shape[1]), dtype=np.float64)
    correct = np.arange(len(y))
    weights = sample_weights if sample_weights is not None else np.ones(len(y))
    regularization = .012 * np.clip(.004 / recipe.lr, .5, 3)
    # Frozen MLP plus a regularized correction in logit space. Only the
    # current and archived public training rows enter the gradient.
    for _ in range(48):
        if time.monotonic() >= deadline:
            break
        logits = base + design @ coef
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        p = exp / exp.sum(axis=1, keepdims=True)
        p[correct, y] -= 1
        gradient = design.T @ (p * weights[:, None]) / weights.sum()
        gradient[:-1] += regularization * coef[:-1]
        coef -= .3 * gradient
    return coef, base + design @ coef


def _sensor_drift_alignment(train, old_window, scale):
    """Estimate drift shared by classes without confusing it with class mix."""
    shifts, scales = [], []
    for label in np.unique(train["y"]):
        before = old_window.x_train[old_window.y_train == label]
        latest = train["x"][train["y"] == label]
        if min(len(before), len(latest)) < 12:
            continue
        low_old, mid_old, high_old = np.quantile(before, [.20, .50, .80], axis=0)
        low_now, mid_now, high_now = np.quantile(latest, [.20, .50, .80], axis=0)
        shifts.append((mid_now - mid_old) / scale)
        scales.append(np.log((high_now - low_now + .18 * scale) / (high_old - low_old + .18 * scale)))
    if len(shifts) < 3:
        return None
    movement = np.median(shifts, axis=0)
    agreement = np.mean(np.sign(shifts) == np.sign(movement), axis=0)
    movement = np.where(agreement >= .75, np.clip(movement, -1.2, 1.2), 0.)
    ratios = np.clip(np.median(scales, axis=0), -.32, .32)
    if np.quantile(np.maximum(np.abs(movement), np.abs(ratios)), .85) < .12:
        return None
    return movement, ratios


def _trace(score, loss=None, strength=None):
    result = {"validation": score.metrics, "cohorts": score.cohorts}
    if loss is not None:
        result["train_loss"] = loss
    if strength is not None:
        result["strength"] = strength
    return result


def _recent_shift(train, previous):
    x, earlier = train["x"], previous.x_train
    spread, old_spread = x.std(axis=0), earlier.std(axis=0, dtype=np.float64)
    floor = np.maximum(1e-8, .035 * np.maximum(spread, old_spread))
    movement = np.abs(np.median(x, axis=0) - np.median(earlier, axis=0))
    location_shift = np.quantile(movement / np.maximum.reduce((old_spread, .15 * spread, floor)), .85)
    spread_shift = np.quantile(np.abs(np.log((spread + floor) / (old_spread + floor))), .85)
    location_y = np.mean(train["y"]) - np.mean(previous.y_train)
    target_scale = max(np.std(previous.y_train), .25 * np.std(train["y"]), 1e-8)
    return location_shift >= .27 or spread_shift >= .24 or abs(location_y) / target_scale >= .24


def search(parent, train, validation, gate: StageGate, incumbent, reference,
           selected_recipes, deadline, old_windows=(), measured_options=(), recovered_specialists=()):
    """Validate candidate families and rank the viable continuations."""
    best = None
    alternatives = {}
    challengers = {}
    safe_probe = None
    attempts = []
    historic_floor = retention_points(parent, old_windows, gate.metric, gate.direction)
    active_specialists = tuple(
        head for head in parent.scopes
        if head.config["kind"] == "spectral_ridge" and "route_coef" in head.tensors
    )
    retained_specialists = active_specialists or recovered_specialists
    # Require evidence on both an older era and the current projection before
    # a wider search can replace the incumbent.
    guarded = bool(old_windows) and (gate.profile != "B" or has_bearing_support(train))
    initial_steps = parent.meta["steps"]
    recovery_target = None
    if old_windows:
        previous = old_windows[-1].score
        recovery_target = previous * .90 if gate.direction == "higher" else previous / .90

    def recovered(value):
        return value >= recovery_target if gate.direction == "higher" else value <= recovery_target

    def rank(score, retained, arm):
        base, tie = gate.rank(score, incumbent)
        if gate.profile == "B":
            base /= max(1e-7, abs(incumbent.metrics[gate.metric]))
        if gate.profile == "C" and "neural" in arm and gate.metric == "rmse" and score.losses is not None:
            # Prefer a simpler fit when its paired gain is within the noise
            # of the higher-capacity head on the available release.
            delta = score.losses - incumbent.losses
            denominator = 2 * max(1e-7, incumbent.metrics["rmse"] ** 2) * np.sqrt(len(delta))
            base += float(np.clip(.8 * delta.std() / denominator, .018, .045))
        return base + .017 * (5 - retained), tie

    def candidate_rank(candidate):
        return rank(candidate.score, candidate.retention, candidate.recipe.arm)

    def consider(model, score, recipe, strength, retention=None):
        nonlocal best, safe_probe
        head = model.scopes[-1] if model.scopes else model.learned
        offset = head.config["offset"] if head is not None else 0.
        upper = head.config["upper"] if head is not None else 0.
        trial_rate = 0. if recipe.arm.endswith("_histogram") else recipe.lr
        measurement = (recipe.arm, recipe.epochs, trial_rate, strength,
                       model.meta["steps"] - initial_steps, round(offset, 8), round(upper, 8))
        if measurement in measured_options:
            return "already_measured_on_projection", None
        preserve_specialist = recipe.arm == "drift_keep_specialist"
        status = gate.check(score, incumbent, improve=not preserve_specialist)
        if preserve_specialist and gate.gain(score, incumbent) < -1e-8:
            return "main_metric_degraded", None
        if status in ("passed", "gain_below_minimum") and reference is not None:
            original_status = status
            status = gate.check(score, reference, improve=False)
            if status == "passed":
                status = original_status
        if status not in ("passed", "gain_below_minimum"):
            margin = .006 if gate.profile == "A" else .015 * incumbent.metrics[gate.metric]
            if (head is not None and gate.gain(score, incumbent) >= -margin
                    and (safe_probe is None or rank(score, 5, recipe.arm)
                         < rank(safe_probe.score, 5, safe_probe.recipe.arm))):
                retained = (retention_points(model, old_windows, gate.metric, gate.direction)
                            if retention is None else retention)
                allowance = 0. if recipe.experimental else .20
                if retained + allowance + 1e-9 >= historic_floor:
                    safe_probe = Candidate(model, score, recipe, strength, retained, measurement)
            return status, None
        retained = (retention_points(model, old_windows, gate.metric, gate.direction)
                    if retention is None else retention)
        allowed_loss = 0.
        if not recipe.experimental:
            gain = gate.gain(score, incumbent) / max(1e-7, abs(incumbent.metrics[gate.metric]))
            allowed_loss = min(.45, .13 + 1.2 * max(0., gain))
            if (recovery_target is not None and gain > .075
                    and not recovered(incumbent.metrics[gate.metric])):
                remaining = abs(incumbent.metrics[gate.metric] - recovery_target)
                progress = min(1., gate.gain(score, incumbent) / max(1e-7, remaining))
                if progress > .40:
                    allowed_loss = max(allowed_loss, min(1.2, .17 + 2.6 * gain + .58 * progress))
                if gain > .12 and recovered(score.metrics[gate.metric]):
                    allowed_loss = max(allowed_loss, min(2.5, .30 + 4.8 * gain))
        if retained + allowed_loss + 1e-9 < historic_floor:
            return "historical_retention_floor", retained
        if status == "passed":
            current_rank = rank(score, retained, recipe.arm)
            if model.scopes:
                family = ("kept_specialist" if preserve_specialist else
                          "constrained_mix" if recipe.arm == "constrained_mix" else
                          "calibration" if head.config["kind"] in ("calibration", "prior_calibration") else
                          "scoped" if recipe.arm.startswith("scoped_") else "continuation")
            elif head is None:
                family = "network"
            else:
                if "relative_spread" in head.tensors:
                    family = "condition_kernel"
                else:
                    family = ("manifold" if recipe.arm.endswith("_manifold") and head.config["kind"] != "kernel_ridge"
                              else head.config["kind"])
            pool = challengers if recipe.experimental else alternatives
            previous = pool.get(family)
            if previous is None or current_rank < candidate_rank(previous):
                pool[family] = Candidate(copy.deepcopy(model), score, recipe, strength, retained, measurement)
            if not recipe.experimental and (best is None or current_rank < candidate_rank(best)):
                best = alternatives[family]
        if (status == "gain_below_minimum"
                and (safe_probe is None or rank(score, retained, recipe.arm) < candidate_rank(safe_probe))):
            safe_probe = Candidate(copy.deepcopy(model), score, recipe, strength, retained, measurement)
        return status, retained

    def results():
        rivals = sorted((value for value in alternatives.values() if value is not best),
                        key=candidate_rank)
        if gate.profile == "B" and not has_bearing_support(train):
            # With few bearing labels, reserve the second measurement for a
            # simpler continuation instead of two new fits with similar risk.
            network = alternatives.get("network")
            if network is not None and network is not best:
                rivals = [network, *(value for value in rivals if value is not network)]
        ordinary = [best, *rivals] if best is not None else []
        champion = best.score if best is not None else incumbent
        required_retention = max(historic_floor, best.retention if best is not None else historic_floor)
        if (retained_specialists and old_windows and best is not None and len(best.model.scopes) < MAX_SCOPES
                and not any(head.config["kind"] == "spectral_ridge" for head in best.model.scopes)
                and time.monotonic() + .35 < deadline):
            arm = Recipe("drift_keep_specialist", best.recipe.epochs, best.recipe.lr, True)
            entry = {"arm": arm.arm, "epochs": arm.epochs, "learning_rate": arm.lr,
                     "status": "evaluated", "evaluations": []}
            attempts.append(entry)
            for strength in (1., .66, .36):
                model = copy.copy(best.model)
                room = MAX_SCOPES - len(model.scopes)
                carried = tuple(LearnedHead({**head.config, "strength": strength * head.config["strength"]},
                                             head.tensors) for head in retained_specialists[-room:])
                model.scopes = (*model.scopes, *carried)
                score = gate.score(model.predict(validation["x"]))
                status, retained = consider(model, score, arm, strength)
                entry["evaluations"].append({**_trace(score, strength=strength), "gate": status,
                                             "historical_retention_proxy": retained})
        eligible = []
        for candidate in challengers.values():
            if candidate.retention + 1e-9 < required_retention:
                continue
            gain = gate.gain(candidate.score, champion)
            current = champion.metrics[gate.metric]
            if gate.profile == "A":
                supported = gain >= .008
            elif len(validation["y"]) < 72:
                supported = gain >= .035 * current
            else:
                supported = gate.paired_support(candidate.score, champion, minimum=.014)
            if candidate.recipe.arm == "drift_keep_specialist":
                supported |= gain >= -1e-8 and candidate.retention >= required_retention + .025
            if supported and gate.check(candidate.score, champion, improve=False) == "passed":
                eligible.append(candidate)
        if eligible:
            proposed = min(eligible, key=candidate_rank)
            return [proposed, *ordinary], safe_probe, attempts
        return ordinary, safe_probe, attempts

    if selected_recipes and time.monotonic() < deadline:
        recipe = selected_recipes[0]
        raw = validation["x"]
        base = parent.predict_normalized(parent.normalized(raw))
        prefix = parent
        if len(parent.scopes) == MAX_SCOPES:
            prefix = copy.copy(parent)
            prefix.scopes = parent.scopes[1:]
        prefix_val = base if prefix.learned is None and not prefix.scopes else prefix.predict(raw)
        archive = None
        if guarded and gate.profile in ("B", "C") and gate.metric == "rmse":
            archive = np.concatenate([window.x_check for window in old_windows])
            old_prediction = parent.predict(archive)
            prefix_prediction = old_prediction if prefix is parent else prefix.predict(archive)
            native_prediction = parent.predict_normalized(parent.normalized(archive))
            windows_split = np.cumsum([len(window.y_check) for window in old_windows[:-1]], dtype=int)

        def preserving(head, updates, arm, strengths, router=None, routing=None):
            active = head if router is None else LearnedHead(head.config, {**head.tensors, **router})
            strength_map = active.gate(raw)
            coverage = float(np.mean(strength_map))
            min_coverage = .22 if router is not None and "route_bounds" in router else .35
            if router is not None and coverage < min_coverage:
                return None
            effective = head.config["kind"] in ("calibration", "prior_calibration")
            scale = parent.meta["target_scale"]
            output = head.response(raw, prefix_val if effective else base, scale)
            direction = output - prefix_val
            direction *= strength_map[:, None] if direction.ndim == 2 else strength_map
            limit = 1.
            if archive is not None and arm.experimental:
                historical_response = head.response(
                    archive, prefix_prediction if effective else native_prediction, scale)
                historical_gate = active.gate(archive)
                delta = (historical_response - prefix_prediction) * historical_gate
                limit = .995 * regression_blend_limit(old_windows, old_prediction, prefix_prediction, delta)
            entry = {"arm": arm.arm, "epochs": arm.epochs, "learning_rate": arm.lr,
                     "status": "evaluated", "coverage": coverage, "retention_step_limit": limit,
                     "evaluations": []}
            if routing is not None:
                entry["routing"] = routing
            attempts.append(entry)
            steps = dict.fromkeys(min(float(value), limit) for value in strengths)
            for strength in steps:
                if strength < .007 or time.monotonic() >= deadline:
                    break
                model = install(parent, head, updates, strength, router=router, preserve_parent=True)
                mask = strength * strength_map > 1e-5
                updated = prefix_val.copy()
                updated[mask] += strength * direction[mask]
                score = gate.score(updated)
                retained = None
                if archive is not None and arm.experimental:
                    mask = strength * historical_gate > 1e-5
                    historical_updated = prefix_prediction.copy()
                    historical_updated[mask] += strength * delta[mask]
                    retained = retention_points_for_predictions(
                        old_windows, np.split(historical_updated, windows_split),
                        gate.metric, gate.direction, 0)
                outcome, retained = consider(model, score, arm, strength, retained)
                entry["evaluations"].append({**_trace(score, strength=strength), "gate": outcome,
                                             "historical_retention_proxy": retained})
            return limit

        if gate.profile == "C":
            target_spread = float(np.std(train["y"]))
            stage_cap = max(1., float(np.quantile(train["y"], .91)) + .14 * target_spread)
        try:
            if gate.profile == "A":
                calibration = prior_calibration(parent, train) if guarded else None
            else:
                calibration = output_calibration(parent, train)
            if calibration is not None:
                name = "class_prior_calibration" if gate.profile == "A" else "output_calibration"
                arm = Recipe(name, 1, 0., gate.profile == "A")
                preserving(calibration, 1, arm, (.94, .58))
            router, routing = fit_router(train, validation, old_windows, parent.meta["seed"])
            prospects = {}
            if router is not None and time.monotonic() + 1 < deadline:
                specialist = next(fitted_heads(
                    parent, train, validation, (), recipe, gate.profile, deadline, guarded=False), None)
                if specialist is not None:
                    head, updates = specialist
                    arm = Recipe("scoped_specialist", 1, recipe.lr)
                    preserving(head, updates, arm, (.98,), router, routing)
            for head, updates in fitted_heads(
                    parent, train, validation, old_windows, recipe, gate.profile, deadline, guarded=guarded):
                name = head.config["kind"]
                if "relative_spread" in head.tensors:
                    name = "condition_kernel"
                if "rotation" in head.tensors:
                    rows, cols = head.tensors["rotation"].shape
                    name += "_manifold" if rows > cols else "_rapid"
                new_head = head.config["kind"] == "kernel_ridge"
                arm = Recipe("supervised_" + name, 1, recipe.lr, new_head)
                entry = {"arm": arm.arm, "epochs": 1, "learning_rate": arm.lr,
                         "status": "evaluated", "evaluations": []}
                attempts.append(entry)
                full = head.predict(raw, base, parent.meta["target_scale"])
                if archive is not None:
                    performance = gate.score(full)
                    if gate.gain(performance, incumbent) > .018 * incumbent.metrics[gate.metric]:
                        value = performance.metrics[gate.metric]
                        previous = prospects.get(name)
                        if previous is None or value < previous[0]:
                            prospects[name] = (value, head, updates)
                trials = [(head, full, strength) for strength in (.95, .70, .42, .20)]
                if gate.profile == "C":
                    offset = .12 * target_spread
                    lower = LearnedHead({**head.config, "offset": head.config["offset"] - offset},
                                        head.tensors)
                    trials.append((lower, lower.predict(raw, base, parent.meta["target_scale"]), .92))
                    cap = min(stage_cap, head.config["upper"])
                    bounded = LearnedHead({**head.config, "upper": cap}, head.tensors)
                    trials.append((bounded, bounded.predict(raw, base, parent.meta["target_scale"]), .95))
                for fitted, output, strength in trials:
                    model = install(parent, fitted, updates, strength)
                    score = gate.score((1 - strength) * base + strength * output)
                    outcome, retained = consider(model, score, arm, strength)
                    entry["evaluations"].append({**_trace(score, strength=strength), "gate": outcome,
                                                 "head_offset": fitted.config["offset"],
                                                 "head_upper": fitted.config["upper"],
                                                 "historical_retention_proxy": retained})
                    if time.monotonic() >= deadline:
                        break
                if router is not None and time.monotonic() + .35 < deadline:
                    local_arm = Recipe("scoped_" + name, 1, recipe.lr, new_head)
                    strengths = (.98, .64, .35) if new_head else (.98,)
                    limit = preserving(head, updates, local_arm, strengths, router, routing)
                    if (archive is not None and limit is not None and limit < .52
                            and time.monotonic() + .45 < deadline):
                        focus = {**router, "route_bounds": np.array([.49, .86])}
                        local_arm = Recipe("scoped_focus_" + name, 1, recipe.lr, True)
                        preserving(head, updates, local_arm, (.98, .64, .35), focus, routing)
                if (parent.learned is not None or parent.scopes) and time.monotonic() + .45 < deadline:
                    continuous = Recipe("continuation_" + name, 1, recipe.lr, new_head)
                    strengths = (.91, .60, .36, .16) if new_head else (.82, .46)
                    preserving(head, updates, continuous, strengths)
            ranked_prospects = sorted(prospects.values(), key=lambda trial: trial[0])
            room = min(3, MAX_SCOPES - len(parent.scopes))
            mix = ranked_prospects[:room]
            if len(mix) >= 2 and time.monotonic() + 1.0 < deadline:
                scale = parent.meta["target_scale"]
                indices = np.arange(len(train["y"]))
                if len(indices) > 2300:
                    rng = np.random.default_rng(parent.meta["seed"] + 682)
                    indices = rng.choice(indices, 2300, replace=False)
                calibration_x = train["x"][indices]
                calibration_base = parent.predict(calibration_x)
                calibration_native = parent.predict_normalized(parent.normalized(calibration_x))
                old_basis = np.column_stack([
                    head.response(archive, native_prediction, scale) - old_prediction
                    for _, head, _ in mix
                ])
                calibration_basis = np.column_stack([
                    head.response(calibration_x, calibration_native, scale) - calibration_base
                    for _, head, _ in mix
                ])
                weights = constrained_regression_weights(
                    old_windows, old_prediction, old_basis,
                    calibration_base - train["y"][indices], calibration_basis)
                if weights is not None:
                    weight = float(weights.sum())
                    carry = 1. - weight
                    model = parent
                    for coefficient, (_, head, updates) in zip(weights, mix, strict=True):
                        carry += coefficient
                        if coefficient > 0.:
                            model = install(model, head, updates, float(coefficient / carry),
                                            preserve_parent=True)
                    arm = Recipe("constrained_mix", 1, recipe.lr, True)
                    score = gate.score(model.predict(raw))
                    outcome, retained = consider(model, score, arm, weight)
                    attempts.append({"arm": arm.arm, "epochs": 1, "learning_rate": arm.lr,
                                     "status": "evaluated", "weights": weights.tolist(),
                                     "evaluations": [{**_trace(score, strength=weight), "gate": outcome,
                                                      "historical_retention_proxy": retained}]})
            if ranked_prospects and time.monotonic() + 1.0 < deadline:
                _, head, updates = ranked_prospects[0]
                response_router = fit_response_router(prefix, train, validation, old_windows, head)
                if response_router is not None:
                    arm = Recipe("scoped_response_" + head.config["kind"], 1, recipe.lr, True)
                    preserving(head, updates, arm, (.98, .68, .38), response_router)
            if (guarded and gate.profile in ("B", "C") and time.monotonic() + 1.2 < deadline
                    and _recent_shift(train, old_windows[-1])):
                head = fit_spectral_ridge(parent, train, gate.profile)
                specialists = [] if head is None else [("drift_spectral", head, 1)]
                if gate.profile == "B" and head is not None and time.monotonic() + .8 < deadline:
                    refined = fit_active_spectral(parent, train, head)
                    if refined is not None:
                        specialists.append(("drift_active", refined, 1))
                if gate.profile == "C" and time.monotonic() + 1.4 < deadline:
                    engine = fit_condition_forest(parent, train)
                    if engine is not None:
                        specialists.append(("drift_conditions", *engine))
                for name, head, steps in specialists:
                    arm = Recipe(name, 1, recipe.lr, True)
                    limit = preserving(head, steps, arm, (1., .78, .52))
                    if (router is not None and limit is not None and limit < .80
                            and time.monotonic() + .45 < deadline):
                        routed = Recipe(name + "_local", 1, recipe.lr, True)
                        preserving(head, steps, routed, (.98, .72, .45), router, routing)
                    if old_windows and limit is not None and limit < .62 and time.monotonic() + .8 < deadline:
                        unblended = gate.score(head.response(raw, base, parent.meta["target_scale"]))
                        if gate.paired_support(unblended, incumbent, minimum=.025):
                            response = fit_response_router(prefix, train, validation, old_windows, head)
                            if response is not None:
                                routed = Recipe(name + "_response", 1, recipe.lr, True)
                                preserving(head, steps, routed, (.98, .72, .45), response)
        except (ImportError, np.linalg.LinAlgError, TimeoutError) as exc:
            attempts.append({"arm": "supervised_fit", "epochs": 0, "learning_rate": recipe.lr,
                             "status": type(exc).__name__, "evaluations": []})

    if time.monotonic() >= deadline:
        return results()
    # The inherited network remains a viable alternate during a new shift.
    # Score that alternate against the full selected model, including its head.
    if parent.learned is not None or parent.scopes:
        parent = copy.copy(parent)
        parent.learned = None
        parent.scopes = ()
    x, y, sample_weights = learning_examples(parent, train, validation, old_windows)
    vx = parent.normalized(validation["x"])

    severe_underestimate = (gate.profile == "C" and recovery_target is not None
                            and not recovered(incumbent.metrics[gate.metric])
                            and incumbent.metrics.get("signed_bias", 0) < -.4 * incumbent.metrics["rmse"])
    if severe_underestimate:
        # A changed phase can invalidate the old calibration. Reserve one
        # lighter-replay solve if ordinary rehearsal cannot restore performance.
        selected_recipes = [*selected_recipes, Recipe("recovery", 1, .004)]
    alignment = None
    if len(selected_recipes) > 1:
        extra = "discriminant" if gate.profile == "A" else "projection"
        if not any(recipe.arm == extra for recipe in selected_recipes):
            selected_recipes = [*selected_recipes, Recipe(extra, 1, .003)]
        if gate.profile in ("B", "C"):
            selected_recipes = [*selected_recipes, Recipe("leaf", 1, .003)]
            if recovery_target is not None and not recovered(incumbent.metrics[gate.metric]):
                selected_recipes = [*selected_recipes, Recipe("projection_recovery", 1, .003)]
    if gate.profile == "A" and old_windows and gate.shift > .18 and len(selected_recipes) > 1:
        alignment = _sensor_drift_alignment(train, old_windows[-1], parent.scale)
        if alignment is not None:
            selected_recipes = [*selected_recipes, Recipe("sensor_alignment", 1, 0.)]

    for recipe in selected_recipes:
        if time.monotonic() >= deadline:
            break
        if recipe.arm == "recovery" and best is not None and recovered(best.score.metrics[gate.metric]):
            continue
        if recipe.arm == "projection_recovery" and best is not None and recovered(best.score.metrics[gate.metric]):
            continue
        if recipe.arm == "leaf" and best is not None:
            if gate.gain(best.score, incumbent) > .09 * incumbent.metrics[gate.metric]:
                continue
        entry = {"arm": recipe.arm, "epochs": recipe.epochs, "learning_rate": recipe.lr,
                 "evaluations": []}
        attempts.append(entry)
        if recipe.arm == "leaf":
            trees = fit_trees(parent, x, y, sample_weights, gate.profile, deadline)
            if not trees:
                entry["status"] = "leaf_unavailable"
                continue
            model = copy.deepcopy(parent)
            old = parent.meta.get("leaf_residuals", [])
            for count in (len(trees), max(1, len(trees) // 2)):
                model.meta["leaf_residuals"] = [*old, *trees[:count]]
                score = gate.score(model.predict_normalized(vx))
                outcome, retained = consider(model, score, recipe, count / len(trees))
                entry["evaluations"].append({**_trace(score, strength=count / len(trees)), "gate": outcome,
                                             "historical_retention_proxy": retained})
            continue
        if recipe.arm == "discriminant":
            try:
                fitted = fit_discriminant(parent, x, y, sample_weights, regularization=.19)
            except np.linalg.LinAlgError:
                entry["status"] = "discriminant_solve_failed"
                continue
            if fitted is None:
                entry["status"] = "discriminant_unavailable"
                continue
            affine, bias = fitted
            model = copy.deepcopy(parent)
            base = np.asarray(parent.meta.get("classification_residual", np.zeros_like(affine)))
            for strength in (.72, .45, .22):
                model.params["w2"] = (1 - strength) * parent.params["w2"]
                model.params["b2"] = (1 - strength) * parent.params["b2"] + strength * bias
                model.meta["classification_residual"] = ((1 - strength) * base + strength * affine).tolist()
                reset_adam(model, ("w2", "b2"))
                score = gate.score(model.predict_normalized(vx))
                outcome, retained = consider(model, score, recipe, strength)
                entry["evaluations"].append({**_trace(score, strength=strength), "gate": outcome,
                                             "historical_retention_proxy": retained})
            continue
        if recipe.arm in ("projection", "projection_recovery"):
            active_recovery = recipe.arm == "projection_recovery"
            rx, ry, wt = (learning_examples(parent, train, validation, old_windows, share=.16)
                          if active_recovery else (x, y, sample_weights))
            try:
                fitted = fit_regression(parent, rx, ry, wt, gate.profile, deadline,
                                        strength=.38 if active_recovery else
                                        float(np.clip(.003 / recipe.lr, .45, 2.5)))
            except np.linalg.LinAlgError:
                entry["status"] = "projection_solve_failed"
                continue
            if fitted is None:
                entry["status"] = "projection_unavailable"
                continue
            model = copy.deepcopy(parent)
            for strength in (1.0, .65, .34):
                install_regression(model, parent, fitted, strength)
                reset_adam(model, ("w2", "b2"))
                score = gate.score(model.predict_normalized(vx))
                loss = float(np.mean((fitted["train_error"] - strength * fitted["train_delta"]) ** 2))
                outcome, retained = consider(model, score, recipe, strength)
                entry["evaluations"].append({**_trace(score, loss=loss, strength=strength), "gate": outcome,
                                             "historical_retention_proxy": retained})
                if time.monotonic() >= deadline:
                    break
            if time.monotonic() < deadline and (old_windows or gate.shift > .15):
                local = copy.deepcopy(parent)
                if install_local(local, parent, fitted, .82):
                    score = gate.score(local.predict_normalized(vx))
                    local_recipe = Recipe(recipe.arm + "_local", recipe.epochs, recipe.lr)
                    outcome, retained = consider(local, score, local_recipe, .82)
                    entry["evaluations"].append({**_trace(score, strength=.82), "scope": "training_support",
                                                 "gate": outcome, "historical_retention_proxy": retained})
            continue
        if recipe.arm == "sensor_alignment":
            model = copy.deepcopy(parent)
            movement, ratios = alignment
            for strength in (.80, .45):
                model.mean = parent.mean + parent.scale * movement * strength
                model.scale = parent.scale * np.exp(ratios * strength)
                prediction = model.predict(validation["x"])
                score = gate.score(prediction)
                outcome, retained = consider(model, score, recipe, strength)
                entry["evaluations"].append({**_trace(score, strength=strength),
                                             "gate": outcome, "historical_retention_proxy": retained})
            continue
        if recipe.arm == "logistic":
            if x.shape[1] > 384:
                entry["status"] = "logistic_head_unavailable"
                continue
            correction, adjusted_logits = fit_class_residual(parent, x, y, recipe, sample_weights, deadline)
            max_logit = adjusted_logits.max(axis=1)
            loss = float(np.mean(max_logit + np.log(np.exp(adjusted_logits - max_logit[:, None]).sum(axis=1))
                                 - adjusted_logits[np.arange(len(y)), y]))
            model = copy.deepcopy(parent)
            base = np.asarray(parent.meta.get("classification_residual", np.zeros_like(correction[:-1])))
            for strength in (1.0, .60, .30):
                model.meta["classification_residual"] = (base + strength * correction[:-1]).tolist()
                model.params["b2"] = parent.params["b2"] + strength * correction[-1]
                reset_adam(model, ("b2",))
                score = gate.score(model.predict_normalized(vx))
                outcome, retained = consider(model, score, recipe, strength)
                entry["evaluations"].append({**_trace(score, loss=loss if strength == 1 else None, strength=strength),
                                             "gate": outcome, "historical_retention_proxy": retained})
                if time.monotonic() >= deadline:
                    break
            continue
        if recipe.arm in ("ridge", "asymmetric", "recovery", "interactions"):
            # Avoid a large dense solve on a schema outside the three known profiles.
            width = x.shape[1] * (2 if gate.profile == "B" else 1) + parent.meta["hidden"]
            if width > 384 or len(y) < 12:
                entry["status"] = "head_unavailable"
                continue
            try:
                rx, ry, weights = (learning_examples(parent, train, validation, old_windows, share=.12)
                                   if recipe.arm == "recovery" else (x, y, sample_weights))
                model, coefficients, pairs, (error, fitted) = replay_head(
                    parent, rx, ry, recipe, gate.profile, weights,
                    cold_start=not old_windows or recipe.arm == "recovery")
                for strength in (1.0, .55, .25):
                    apply_head(model, parent, coefficients, pairs, strength, gate.profile)
                    score = gate.score(model.predict_normalized(vx))
                    residual = error - strength * fitted
                    loss = float(np.mean(residual ** 2))
                    outcome, retained = consider(model, score, recipe, strength)
                    entry["evaluations"].append({**_trace(score, loss=loss, strength=strength),
                                                 "gate": outcome, "historical_retention_proxy": retained})
                    if time.monotonic() >= deadline:
                        break
            except np.linalg.LinAlgError:
                entry["status"] = "head_solve_failed"
            continue

        model = copy.deepcopy(parent)
        model.meta["learning_rate"] = recipe.lr
        weights = sample_weights
        if recipe.arm == "balanced":
            counts = np.bincount(y)
            weights = np.clip(np.sqrt(len(y) / (len(counts) * counts[y])), .6, 2.5)
            if sample_weights is not None:
                weights *= sample_weights
        elif gate.profile == "C":
            model.meta["overestimate_weight"] = 1.35
        failures = 0
        for _ in range(recipe.epochs):
            try:
                loss = model.fit_normalized(x, y, 1, sample_weight=weights, deadline=deadline)[0]
            except TimeoutError:
                entry["status"] = "budget_exhausted"
                break
            score = gate.score(model.predict_normalized(vx))
            outcome, retained = consider(model, score, recipe, 1.0)
            entry["evaluations"].append({**_trace(score, loss=loss), "gate": outcome,
                                         "historical_retention_proxy": retained,
                                         "epoch": model.meta["epochs"], "steps": model.meta["steps"]})
            if gate.profile == "A" and outcome not in ("passed", "gain_below_minimum"):
                blended = copy.deepcopy(model)
                for key in model.params:
                    blended.params[key] = .5 * (parent.params[key] + model.params[key])
                reset_adam(blended, blended.params)
                blended_score = gate.score(blended.predict_normalized(vx))
                blend_outcome, retained = consider(blended, blended_score, recipe, .5)
                entry["evaluations"].append({**_trace(blended_score, strength=.5),
                                             "gate": blend_outcome, "historical_retention_proxy": retained,
                                             "epoch": model.meta["epochs"],
                                             "steps": model.meta["steps"]})
                if blend_outcome == "passed":
                    outcome = blend_outcome
            failures = failures + 1 if outcome != "passed" else 0
            if failures >= 2:
                break
    return results()
