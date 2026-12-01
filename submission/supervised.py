"""Fit compact, parent-regularized candidates on released training labels."""

import copy
import time
import warnings

import numpy as np

from baselines.learned_head import (
    LearnedHead, fit_features, kernel_basis, regime_indices, regression_kernel, spectral_columns,
    spectral_kernel_columns, standardized, transform,
)
from baselines.model import MAX_SCOPES
from rehearsal import training_rows


def _limit_rows(x, y, replay, rng, limit=10000):
    if len(x) <= limit:
        return x, y, replay
    old = np.flatnonzero(replay)
    live = np.flatnonzero(~replay)
    reserve = min(len(old), limit // 3)
    live_size = min(len(live), limit - reserve)
    take = np.concatenate((
        rng.choice(live, live_size, replace=False),
        rng.choice(old, min(len(old), limit - live_size), replace=False),
    ))
    return x[take], y[take], replay[take]


def output_calibration(parent, train):
    """Correct a systematic output offset with a one-dimensional ridge fit."""
    if len(train["y"]) < 24 or len(parent.scopes) >= MAX_SCOPES:
        return None
    x, target = train["x"], train["y"]
    if len(target) > 3000:
        rng = np.random.default_rng(parent.meta["seed"] + 1945)
        take = rng.choice(len(x), 3000, replace=False)
        x, target = x[take], target[take]
    prediction = parent.predict(x)
    center = float(np.mean(prediction))
    target_center = float(np.mean(target))
    centered = prediction - center
    shrink = max(1., .12 * float(np.var(target)))
    covariance = float(np.mean(centered * (target - target_center)))
    slope = float(np.clip((covariance + shrink) / (np.mean(centered ** 2) + shrink), .35, 2.8))
    bias = target_center - slope * center
    upper = max(1., float(np.quantile(target, .998)) + .48 * float(np.std(target)))
    return LearnedHead({"kind": "calibration", "strength": 1., "offset": bias,
                        "upper": upper, "bandwidth": 1.}, {"slope": np.array(slope)})


def prior_calibration(parent, train):
    """Correct class frequencies using released labels and parent probabilities."""
    if len(train["y"]) < 32 or len(parent.scopes) >= MAX_SCOPES:
        return None
    rows = np.arange(len(train["y"]))
    if len(rows) > 3000:
        rng = np.random.default_rng(parent.meta["seed"] + 231)
        rows = rng.choice(rows, 3000, replace=False)
    labels = train["y"][rows]
    classes = len(parent.meta["classes"])
    observed = np.bincount(labels, minlength=classes).astype(float)
    expected = parent.predict(train["x"][rows]).sum(axis=0)
    prior = max(3., .006 * len(rows))
    log_counts = np.log(observed + prior)
    bias = .65 * (log_counts - np.log(expected + prior)) - .24 * (log_counts - log_counts.mean())
    # A missing class can still occur on other devices or earlier phases.
    bias[observed < 3] = 0.
    bias = np.clip(bias, -.95, .95)
    return LearnedHead({"kind": "prior_calibration", "strength": 1., "offset": 0.,
                        "upper": 1., "bandwidth": 1.}, {"log_bias": bias})


def _kernel(z, target, weights, rng, profile, recipe):
    width = z.shape[1]
    count = min(len(z), 224 if profile == "A" else 168, 59000 // width)
    picked = rng.choice(len(z), count, replace=False, p=weights / weights.sum())
    centers = z[picked].astype(np.float32)
    sample = rng.integers(len(z), size=(2, min(512, len(z))))
    distance = ((z[sample[0]] - z[sample[1]]) ** 2).sum(axis=1)
    bandwidth = max(width * .25, float(np.median(distance)))

    # A few supervised quadratic terms improve extrapolation when the local
    # kernel has little support in validation or a new operating mode.
    response = target - np.average(target, axis=0, weights=weights)
    weighted = response * weights[:, None]
    first_order = np.linalg.norm(z.T @ weighted, axis=1)
    second_order = np.linalg.norm((np.minimum(z ** 2, 9) - 1).T @ weighted, axis=1)
    chosen = np.argsort(first_order + .45 * second_order)[-min(12, width):]
    i, j = np.triu_indices(len(chosen))
    pairs = np.column_stack((chosen[i], chosen[j])).astype(np.int32)
    design = kernel_basis(z, centers, pairs, bandwidth)
    weighted_design = design * np.sqrt(weights[:, None])
    gram = weighted_design.T @ weighted_design
    strength = float(np.clip(.003 / recipe.lr, .55, 2.2))
    regularization = (.0016 if profile == "A" else .00075) * strength * weights.sum()
    gram.flat[::len(gram) + 1] += regularization
    gram[0, 0] -= regularization * .999
    coefficients = np.linalg.solve(gram, design.T @ (target * weights[:, None]))
    return {"centers": centers, "pairs": pairs, "weights": coefficients}, bandwidth, design


def _supported_ridge(z, target, weights, rng, profile, recipe):
    width = z.shape[1]
    size = min(len(z), 800 if profile == "C" else 740, 72000 // width)
    indices = rng.choice(len(z), size, replace=False, p=weights / weights.sum())
    centers = z[indices]
    support_weights = weights[indices]
    center_y = float(np.average(target[indices], weights=support_weights))
    probe = rng.integers(len(centers), size=(2, min(1000, len(centers) * 2)))
    spread = np.sum((centers[probe[0]] - centers[probe[1]]) ** 2, axis=1)
    bandwidth = max(.22 * width, float(np.median(spread)))
    covariance, distance = regression_kernel(centers, centers, bandwidth)
    regularization = (.055 if profile == "C" else .075) * float(np.clip(.003 / recipe.lr, .6, 2.4))
    covariance.flat[::size + 1] += regularization / support_weights
    # Estimate input coverage without counting each center as its own neighbor.
    np.fill_diagonal(distance, np.inf)
    near = distance.min(axis=1)
    low = max(.025, float(np.quantile(near, .87)))
    high = max(low * 2.65, float(np.quantile(near, .995)) * 2.35)
    fitted = np.linalg.solve(covariance, target[indices] - center_y)
    return {"centers": centers, "weights": fitted, "support_bounds": np.array([low, high])}, center_y, bandwidth


def _classification_weights(design, y, weights, classes, recipe):
    from sklearn.linear_model import LogisticRegression

    if np.unique(y).size < 2:
        return None
    model = LogisticRegression(C=float(np.clip(recipe.lr / .003, .25, 3.)),
                               max_iter=100, tol=.0015)
    model.fit(design[:, 1:], y, sample_weight=weights)
    coefficients = np.zeros((design.shape[1], classes))
    coefficients[0] = -18.
    if len(model.classes_) == 2:
        fitted = np.r_[model.intercept_[0], model.coef_[0]] * .5
        coefficients[:, model.classes_] = np.column_stack((-fitted, fitted))
    else:
        coefficients[:, model.classes_] = np.vstack((model.intercept_, model.coef_.T))
    return coefficients


def _rotation(z, weights):
    weighted = (z - np.average(z, axis=0, weights=weights)) * np.sqrt(weights[:, None])
    values, axes = np.linalg.eigh(weighted.T @ weighted / weights.sum())
    return axes / np.sqrt(np.maximum(values, .15))


def _manifold(z, target, weights, profile):
    """Project noisy, correlated measurements onto signal and target axes."""
    width = z.shape[1]
    if width < 10:
        return None
    normalizer = weights / weights.sum()
    data = z - np.sum(z * normalizer[:, None], axis=0)
    covariance = data.T @ (data * normalizer[:, None])
    values, vectors = np.linalg.eigh(covariance)
    order = np.argsort(values)[::-1]
    values, vectors = values[order], vectors[:, order]
    visible = int(np.sum(values >= max(.18, .055 * values[0])))
    rank = min(16 if profile == "A" else 14, max(6, visible), width - 2)
    if visible >= .80 * width and values[0] < 3:
        return None
    principal = vectors[:, :rank]
    remaining = vectors[:, rank:]
    response = target - np.sum(target * normalizer[:, None], axis=0)
    correlation = remaining.T @ (data.T @ (response * normalizer[:, None]))
    directions, strength, _ = np.linalg.svd(correlation / (values[rank:, None] + .45), full_matrices=False)
    extra = min(4, int(np.count_nonzero(strength > 1e-8)))
    basis = principal / np.maximum(values[:rank], .25) ** .36
    return np.column_stack((basis, remaining @ directions[:, :extra]))


def fit_router(train, validation, windows, seed):
    """Fit a gate using features from released current and old training rows."""
    if not windows or len(train["y"]) < 72 or train["x"].shape[1] > 256:
        return None, None
    from sklearn.linear_model import LogisticRegression

    x, _, past = training_rows(train, validation, windows)
    old_indices, current_indices = np.flatnonzero(past), np.flatnonzero(~past)
    if len(old_indices) < 72:
        return None, None
    rng = np.random.default_rng(seed + 147)
    n = min(len(old_indices), len(current_indices), 1200)
    old = x[rng.choice(old_indices, n, replace=False)]
    new = x[rng.choice(current_indices, n, replace=False)]
    split = n * 3 // 4
    fitting = np.concatenate((old[:split], new[:split]))
    center = np.median(fitting, axis=0)
    spread = np.maximum(fitting.std(axis=0), 1e-6 * np.maximum(1., np.abs(center)))

    def design(rows):
        z = np.clip((rows - center) / spread, -6., 6.)
        return np.column_stack((z, np.minimum(z * z, 12.)))

    classifier = LogisticRegression(C=.10, max_iter=75, tol=.002)
    classifier.fit(design(fitting), np.repeat([0, 1], split))
    old_probability = classifier.predict_proba(design(old[split:]))[:, 1]
    new_probability = classifier.predict_proba(design(new[split:]))[:, 1]
    old_retained = float(np.mean(old_probability < .43))
    new_covered = float(np.mean(new_probability > .58))
    balanced = .5 * (old_retained + new_covered)
    if balanced < .68 or min(old_retained, new_covered) < .55:
        return None, None
    router = {"route_center": center, "route_spread": spread,
              "route_coef": np.r_[classifier.intercept_[0], classifier.coef_[0]]}
    return router, {"old_retained": old_retained, "current_covered": new_covered}


def fit_response_router(parent, train, validation, windows, head):
    """Learn where a regression continuation helps on released training rows."""
    from sklearn.linear_model import LogisticRegression

    x, y, past = training_rows(train, validation, windows)
    if past.sum() < 64 or (~past).sum() < 64 or x.shape[1] > 96:
        return None
    rng = np.random.default_rng(parent.meta["seed"] + 6407)
    x, y, past = _limit_rows(x, y, past, rng, limit=2300)
    native = parent.predict_normalized(parent.normalized(x))
    current = parent.predict(x)
    proposed = head.response(x, native, parent.meta["target_scale"])
    step = proposed - current
    strength = np.clip(np.divide(y - current, step, out=np.zeros_like(step),
                                 where=np.abs(step) > 1e-8), 0., 1.)
    squared = step * step
    spread = max(1e-8, float(np.quantile(squared, .78)))
    weight = np.clip(squared / spread, 0., 5.)
    if weight[past].sum() <= 1e-6 or weight[~past].sum() <= 1e-6:
        return None
    weight[past] *= 1.18 * weight[~past].sum() / weight[past].sum()
    positive, negative = weight * strength, weight * (1. - strength)
    if positive.sum() < 8. or negative.sum() < 8.:
        return None

    center = np.median(x, axis=0)
    scale = np.maximum(x.std(axis=0), 1e-6 * np.maximum(1., np.abs(center)))
    z = np.clip((x - center) / scale, -6., 6.)
    phi = np.column_stack((z, np.minimum(z * z, 12.)))
    model = LogisticRegression(C=.05, max_iter=65, tol=.002)
    model.fit(np.concatenate((phi, phi)), np.repeat([0, 1], len(phi)),
              sample_weight=np.r_[negative, positive])
    return {"route_center": center, "route_spread": scale,
            "route_coef": np.r_[model.intercept_[0], model.coef_[0]],
            "route_bounds": np.array([.14, .91])}


def _health_embedding(x, y, weights, features):
    z = standardized(x, features)
    regimes = regime_indices(z, features)
    centers, directions = [], []
    for group in range(len(features.get("conditions", [None]))):
        take = regimes == group
        if take.sum() < 45:
            return None
        block, label, weight = z[take], y[take], weights[take]
        split = np.quantile(label, [.27, .72])
        if split[1] <= split[0]:
            return None
        early, late = label >= split[1], label <= split[0]
        healthy = np.average(block[early], axis=0, weights=weight[early])
        degraded = np.average(block[late], axis=0, weights=weight[late])
        delta = degraded - healthy
        centered = block - np.average(block, axis=0, weights=weight)
        cov = centered.T @ (centered * weight[:, None]) / weight.sum()
        cov.flat[::len(cov) + 1] += .28
        axis = np.linalg.solve(cov, delta)
        centers.append(healthy)
        directions.append(axis / max(.75, float(axis @ delta)))
    return {**features, "healthy_center": np.stack(centers), "health_axis": np.stack(directions)}


def _relative_engine_view(x, features):
    if "conditions" not in features:
        return None
    z = standardized(x, features)
    mode = regime_indices(z, features)
    pooled = features["within"] ** 2
    spread = []
    for i in range(len(features["conditions"])):
        rows = z[mode == i]
        variance = rows.var(axis=0) if len(rows) >= 28 else pooled
        spread.append(np.sqrt(.58 * variance + .42 * pooled))
    return {**features, "relative_spread": np.stack(spread)}


def _histogram(z, target, weights, baseline, scale, seed, n_estimators):
    from sklearn.ensemble import HistGradientBoostingRegressor

    features = np.column_stack((z, baseline / scale))
    estimator = HistGradientBoostingRegressor(
        max_iter=n_estimators, max_leaf_nodes=31, max_depth=8,
        min_samples_leaf=max(8, min(28, len(features) // 160)),
        l2_regularization=1.75, learning_rate=.095, early_stopping=False,
        random_state=seed,
    )
    estimator.fit(features, target[:, 0], sample_weight=weights)
    # HistGradientBoosting's numeric nodes include shrinkage. Export only
    # those nodes and the fitted intercept, never a Python object or pickle.
    roots, nodes, values = [], [], []
    offset = 0
    for (predictor,) in estimator._predictors:
        tree = predictor.nodes
        roots.append(offset)
        local = np.arange(len(tree)) + offset
        leaf = tree["is_leaf"].astype(bool)
        left = np.where(leaf, local, tree["left"] + offset)
        right = np.where(leaf, local, tree["right"] + offset)
        features = np.where(leaf, 0, tree["feature_idx"])
        nodes.append(np.column_stack((features, left, right)).astype(np.int32))
        values.append(np.where(leaf, tree["value"], tree["num_threshold"]))
        offset += len(tree)
    arrays = {"roots": np.asarray(roots, dtype=np.int32),
              "nodes": np.concatenate(nodes), "values": np.concatenate(values)}
    return arrays, float(estimator._baseline_prediction.item())


def _neural(z, target, weights, baseline, scale, seed):
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.neural_network import MLPRegressor

    features = np.column_stack((z, baseline / scale))
    offset = float(np.average(target, weights=weights))
    spread = max(1., float(np.sqrt(np.average((target - offset) ** 2, weights=weights))))
    regressor = MLPRegressor(
        hidden_layer_sizes=(40, 20), activation="tanh", solver="lbfgs",
        alpha=1.35, max_iter=125, max_fun=220, tol=.0015, random_state=seed,
    )
    with warnings.catch_warnings():
        # Reaching the iteration cap still produces a paired-validation trial.
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        regressor.fit(features, (target - offset) / spread, sample_weight=weights)
    tensors = {"response_scale": np.array(spread)}
    for i, (w, b) in enumerate(zip(regressor.coefs_, regressor.intercepts_, strict=True), 1):
        tensors[f"w{i}"], tensors[f"b{i}"] = w, b
    return tensors, offset, int(regressor.n_iter_)


def has_bearing_support(train):
    return len(train["y"]) >= 6 * train["x"].shape[1]


def fit_spectral_ridge(parent, train, profile):
    """Fit the target on a small, noise-regularized quadratic sensor subspace."""
    x, y = train["x"], train["y"]
    width = x.shape[1]
    if not 2 <= width <= 96 or len(x) < max(180, 6 * width):
        return None
    x, y, _ = _limit_rows(x, y, np.zeros(len(y), dtype=bool),
                          np.random.default_rng(parent.meta["seed"] + 133), limit=3600)
    center = np.median(x, axis=0)
    spread = np.maximum(x.std(axis=0), 1e-6 * np.maximum(1., np.abs(center)))
    data = np.clip((x - center) / spread, -9., 9.)
    signal = data - data.mean(axis=0)
    covariance = signal.T @ signal / len(signal)
    values, vectors = np.linalg.eigh(covariance)
    if values[-1] < 1e-9:
        return None
    rank = min(width, 12, max(3, len(x) // 55),
               max(4, int(np.count_nonzero(values > .055 * values[-1]))))
    axes = vectors[:, -rank:] / np.maximum(values[-rank:], .18) ** .40
    basis = spectral_columns(data, axes)
    middle = basis.mean(axis=0)
    centered = basis - middle
    scale = np.ones(len(middle))
    scale[:width] = .015 if profile == "B" else .011
    scale[width:] = .009 if len(x) >= 600 else .032
    if len(x) < 350:
        scale[:width] *= 2.2
    response = .975 * y + .025 * parent.predict(x)
    covariance = centered.T @ centered
    covariance.flat[::len(middle) + 1] += scale * len(x)
    coefficients = np.linalg.solve(covariance, centered.T @ (response - response.mean()))
    intercept = float(response.mean() - middle @ coefficients)
    upper = float(max(1., np.quantile(y, .998) + .45 * y.std()))
    return LearnedHead({"kind": "spectral_ridge", "strength": 1., "offset": intercept,
                        "upper": upper, "bandwidth": 1.},
                       {"scale": np.zeros(width), "center": center, "spread": spread,
                        "spectral_axes": axes, "weights": coefficients})


def fit_active_spectral(parent, train, head):
    """Add smooth residuals along sensor directions that affect the pilot response."""
    x, y = train["x"], train["y"]
    if len(x) < 720:
        return None
    rng = np.random.default_rng(parent.meta["seed"] + 814)
    x, y, _ = _limit_rows(x, y, np.zeros(len(y), dtype=bool), rng, limit=3200)
    z = standardized(x, head.tensors)
    width = z.shape[1]
    axes = head.tensors["spectral_axes"]
    linear, coefficients = np.split(head.tensors["weights"], [width])
    quadratic = np.zeros((axes.shape[1], axes.shape[1]))
    quadratic[np.triu_indices(len(quadratic))] = .5 * coefficients
    curvature = axes @ (quadratic + quadratic.T) @ axes.T
    gradient = linear + 2 * z @ curvature
    values, directions = np.linalg.eigh(z.T @ z / len(z))
    whitening = (directions / np.maximum(values, .25) ** .32) @ directions.T
    adjusted = gradient @ whitening
    _, active = np.linalg.eigh(adjusted.T @ adjusted / len(adjusted))
    active = whitening @ active[:, -min(5, width):]
    projection = z @ active
    centers = projection[rng.choice(len(projection), min(146, len(projection)), replace=False)]
    first, second = rng.integers(len(centers), size=(2, 400))
    bandwidth = max(.20, float(np.median(np.sum((centers[first] - centers[second]) ** 2, axis=1))))
    design = np.column_stack((spectral_columns(z, axes),
                              spectral_kernel_columns(z, active, centers, bandwidth)))
    offset = design.mean(axis=0)
    design -= offset
    target = .985 * y + .015 * parent.predict(x)
    covariance = design.T @ design
    covariance.flat[::len(offset) + 1] += len(x) * .0065
    weights = np.linalg.solve(covariance, design.T @ (target - target.mean()))
    return LearnedHead({**head.config, "bandwidth": bandwidth,
                        "offset": float(target.mean() - offset @ weights)},
                       {**head.tensors, "active_axes": active, "active_centers": centers, "weights": weights})


def fit_condition_forest(parent, train):
    """Separate degradation signals from operation settings before boosting."""
    x, y = train["x"], train["y"]
    if x.shape[1] != 24 or len(x) < 500:
        return None
    x, y, _ = _limit_rows(x, y, np.zeros(len(y), dtype=bool),
                          np.random.default_rng(parent.meta["seed"] + 289), limit=5200)
    features = fit_features(x, parent.meta["paths"], "C")
    weights = np.ones(len(y))
    relative = _relative_engine_view(x, features)
    if relative is None:
        relative = features
    condition = _health_embedding(x, y, weights, relative)
    if condition is None:
        return None
    baseline = parent.predict_normalized(parent.normalized(x))
    adjusted = (.988 * y + .012 * baseline)[:, None]
    iterations = 104
    trees, offset = _histogram(transform(x, condition), adjusted, weights, baseline,
                               parent.meta["target_scale"], parent.meta["seed"], iterations)
    upper = float(max(1., np.quantile(y, .998) + .42 * y.std()))
    return LearnedHead({"kind": "histogram", "strength": 1., "offset": offset,
                        "upper": upper, "bandwidth": 1.}, {**condition, **trees}), iterations


def fitted_heads(parent, train, validation, windows, recipe, profile, deadline, *, guarded=True):
    if len(train["y"]) < 40 or not 1 <= len(parent.meta["paths"]) <= 256:
        return
    x, y, replay = training_rows(train, validation, windows)
    rng = np.random.default_rng(parent.meta["seed"])
    x, y, replay = _limit_rows(x, y, replay, rng)
    memory_share = .58 if profile == "A" else .67
    weights = np.ones(len(y), dtype=np.float64)
    if replay.any():
        weights[replay] = np.clip(memory_share * (~replay).sum() / replay.sum(), .15, 1.25)
    teacher = parent.predict(x)
    # Keep the actual parent's behavior as a small regularizing target on
    # previous public training rows. Current labels drive the new adjustment.
    teacher_share = np.where(replay, .16, .025)[:, None]
    if profile == "A":
        classes = len(parent.meta["classes"])
        target = np.eye(classes)[y]
        balance = np.bincount(y, weights=weights, minlength=classes)[y]
        weights *= np.clip(np.sqrt(weights.sum() / (classes * balance)), .60, 2.8)
        upper = 1.
    else:
        target = y[:, None]
        teacher = teacher[:, None]
        upper = max(1., float(np.quantile(y, .999)) + .6 * float(np.std(y)))
    adjusted = target + teacher_share * (teacher - target)

    features = fit_features(x, parent.meta["paths"], profile)
    z = transform(x, features)
    if time.monotonic() >= deadline:
        return
    out, bandwidth, design = _kernel(z, adjusted, weights, rng, profile, recipe)
    config = {"kind": "kernel", "strength": 1., "offset": 0.,
              "upper": upper, "bandwidth": bandwidth}
    yield LearnedHead(config, {**features, **out}), 1

    if time.monotonic() + 1.5 >= deadline:
        return
    ample_bearing_labels = profile != "B" or has_bearing_support(train)
    projection = _manifold(z, adjusted, weights, profile) if ample_bearing_labels else None
    if projection is not None:
        reduced = {**features, "rotation": projection}
        latent, bw, design_latent = _kernel(transform(x, reduced), adjusted, weights, rng, profile, recipe)
        kind = "kernel"
        if profile == "A":
            coefficients = _classification_weights(design_latent, y, weights, classes, recipe)
            if coefficients is not None:
                latent["weights"] = coefficients
                kind = "logistic"
        yield LearnedHead({**config, "kind": kind, "bandwidth": bw}, {**reduced, **latent}), 1

    if time.monotonic() + 1.5 >= deadline:
        return
    if profile == "A":
        coefficients = _classification_weights(design, y, weights, classes, recipe)
        if coefficients is not None:
            yield LearnedHead({**config, "kind": "logistic"},
                              {**features, **out, "weights": coefficients}), 1
        return
    del design
    if z.shape[1] <= 96:
        # A current-stage fit gives a sharp shift a way to recover. Its older
        # samples still contribute, and retention is evaluated independently.
        rapid = np.where(replay, weights * .28, weights)
        refit = {**features, "rotation": _rotation(z, rapid)}
        rotated = transform(x, refit)
        head, bw, _ = _kernel(rotated, adjusted, rapid, rng, profile, recipe)
        yield LearnedHead({**config, "bandwidth": bw}, {**refit, **head}), 1

    if time.monotonic() + 1.5 < deadline:
        baseline = parent.predict_normalized(parent.normalized(x))
        health = (_health_embedding(x, y, weights, features)
                  if profile == "C" and x.shape[1] == 24 and len(y) >= 160 else None)
        if health is not None:
            sensor_z = transform(x, health)
            residual, bw, _ = _kernel(sensor_z, adjusted - baseline[:, None], weights, rng, profile, recipe)
            yield LearnedHead({**config, "kind": "residual", "bandwidth": bw},
                              {**health, **residual}), 1
        elif profile == "B" and ample_bearing_labels:
            residual, bw, _ = _kernel(z, adjusted - baseline[:, None], weights, rng, profile, recipe)
            yield LearnedHead({**config, "kind": "residual", "bandwidth": bw},
                              {**features, **residual}), 1

    if time.monotonic() + 1.5 < deadline:
        baseline = parent.predict_normalized(parent.normalized(x))
        rounds = 108 if len(y) >= 640 else 70
        trees, offset = _histogram(z, adjusted, weights, baseline, parent.meta["target_scale"],
                                   parent.meta["seed"], rounds)
        config = {**config, "kind": "histogram", "offset": offset, "bandwidth": 1.}
        yield LearnedHead(config, {**features, **trees}), rounds

    if (ample_bearing_labels and len(y) >= 300 and len(train["y"]) >= 220
            and time.monotonic() + 3.0 < deadline):
        neural_features = features if projection is None else {**features, "rotation": projection}
        if len(y) > 4400:
            take = rng.choice(len(y), 4400, replace=False, p=weights / weights.sum())
        else:
            take = np.arange(len(y))
        neural, offset, steps = _neural(
            transform(x[take], neural_features), adjusted[take, 0], weights[take],
            parent.predict_normalized(parent.normalized(x[take])), parent.meta["target_scale"],
            parent.meta["seed"],
        )
        yield LearnedHead({**config, "kind": "neural", "offset": offset, "bandwidth": 1.},
                          {**neural_features, **neural}), max(1, steps)

    if guarded and time.monotonic() + .6 < deadline:
        cover = features if projection is None else {**features, "rotation": projection}
        tz = z if projection is None else transform(x, cover)
        sampling = np.random.default_rng(parent.meta["seed"] + 1601)
        support, offset, bw = _supported_ridge(tz, adjusted[:, 0], weights, sampling, profile, recipe)
        yield LearnedHead({**config, "kind": "kernel_ridge", "offset": offset, "bandwidth": bw},
                          {**cover, **support}), 1

    if guarded and profile == "C" and time.monotonic() + 1.5 < deadline:
        operating = _relative_engine_view(x, features)
        if operating is not None:
            sensor_state = _health_embedding(x, y, weights, operating)
            operating = operating if sensor_state is None else sensor_state
            relative = transform(x, operating)
            sampling = np.random.default_rng(parent.meta["seed"] + 1659)
            support, offset, bw = _supported_ridge(relative, adjusted[:, 0], weights, sampling, profile, recipe)
            yield LearnedHead({**config, "kind": "kernel_ridge", "offset": offset, "bandwidth": bw},
                              {**operating, **support}), 1


def install(parent, head, updates, strength, *, router=None, preserve_parent=False):
    model = copy.copy(parent)
    model.meta = {**parent.meta, "epochs": parent.meta["epochs"] + 1,
                  "steps": parent.meta["steps"] + updates}
    configuration = {**head.config, "strength": float(strength)}
    if router is None and not preserve_parent:
        model.learned = LearnedHead(configuration, head.tensors)
        model.scopes = ()
    else:
        local = LearnedHead(configuration, head.tensors if router is None else {**head.tensors, **router})
        model.scopes = (*parent.scopes, local)[-MAX_SCOPES:]
    return model
