"""Array-only inference for a supervised correction to the inherited model."""

import json
import math
import re

import numpy as np


def setting_columns(paths):
    names = {"settings", "opsettings", "operationsettings", "operatingsettings",
             "condition", "conditions", "workingcondition", "operatingcondition",
             "operatingconditions", "rotationspeed", "rpm", "loadkn"}
    columns = []
    for i, encoded in enumerate(paths):
        try:
            path = json.loads(encoded)
        except json.JSONDecodeError:
            path = (("key", encoded),)
        for kind, value in path:
            if kind != "key":
                continue
            key = re.sub(r"[^a-z0-9]", "", value.lower())
            if key in names or re.fullmatch(r"(?:op|operating)?setting[1-9]", key):
                columns.append(i)
                break
    return np.asarray(columns, dtype=np.int32)


def _distance(x, centers):
    dx = np.sum(x * x, axis=1, keepdims=True)
    dc = np.sum(centers * centers, axis=1)
    return np.maximum(0, dx + dc - 2 * (x @ centers.T))


def fit_features(x, paths, profile):
    # Transform at current data scale before clipping. The parent's original
    # scaler can collapse a newly encountered operating mode to one value.
    scale = np.zeros(x.shape[1], dtype=np.float64)
    if profile in ("A", "B"):
        scale = np.maximum(np.median(np.abs(x), axis=0), np.std(x, axis=0) * .08)
    positive = scale > 1e-9
    transformed = x.copy()
    transformed[:, positive] = np.arcsinh(x[:, positive] / scale[positive])
    center = transformed.mean(axis=0)
    spread = transformed.std(axis=0)
    spread[spread < 1e-10] = 1.0
    z = np.clip((transformed - center) / spread, -9, 9)
    features = {"scale": scale, "center": center, "spread": spread}
    columns = setting_columns(paths) if profile in ("B", "C") else np.empty(0, dtype=np.int32)
    if profile == "C" and len(columns) == 0 and x.shape[1] == 24:
        # The engine projection can use an unnamed 21-sensor, 3-setting
        # vector. Use its trailing settings only if they form compact modes.
        columns = np.arange(21, 24, dtype=np.int32)
    if profile == "A" and x.shape[1] == 128:
        typical_sensor_scale = np.quantile(scale[positive], (.10, .90)) if positive.any() else [1., 1.]
        if typical_sensor_scale[1] > 25 * max(typical_sensor_scale[0], 1e-9):
            features["contrast"] = np.array(1, dtype=np.int32)
    if not 0 < len(columns) <= 6 or len(x) < 120:
        return features

    settings = z[:, columns]
    # Use the largest changes in operating settings as the initial regimes.
    centers = [np.median(settings, axis=0)]
    for _ in range(5):
        distance = _distance(settings, np.asarray(centers)).min(axis=1)
        far = int(np.argmax(distance))
        if distance[far] < .18:
            break
        centers.append(settings[far])
    centers = np.asarray(centers)
    for _ in range(12):
        assigned = _distance(settings, centers).argmin(axis=1)
        sizes = np.bincount(assigned, minlength=len(centers))
        keep = sizes >= max(15, .018 * len(z))
        if keep.sum() < 2:
            return features
        centers = np.stack([settings[assigned == i].mean(axis=0) for i in np.flatnonzero(keep)])
    assigned = _distance(settings, centers).argmin(axis=1)
    if any(np.count_nonzero(assigned == i) < 12 for i in range(len(centers))):
        return features
    explained = np.mean(np.sum((settings - centers[assigned]) ** 2, axis=1))
    if explained > .20 * float(np.var(settings, axis=0).sum()):
        return features
    offsets = np.stack([np.mean(z[assigned == i], axis=0) for i in range(len(centers))])
    conditional = z - offsets[assigned]
    within = np.maximum(np.std(conditional, axis=0), .035)
    features.update(columns=columns, conditions=centers, offsets=offsets, within=within)
    return features


def standardized(x, t):
    x = np.asarray(x, dtype=np.float64)
    active = t["scale"] > 1e-9
    result = x.copy()
    result[:, active] = np.arcsinh(x[:, active] / t["scale"][active])
    return np.clip((result - t["center"]) / t["spread"], -9, 9)


def regime_indices(z, t):
    if "conditions" not in t:
        return np.zeros(len(z), dtype=np.intp)
    return _distance(z[:, t["columns"]], t["conditions"]).argmin(axis=1)


def transform(x, t):
    original = z = standardized(x, t)
    regime = regime_indices(z, t)
    if "conditions" in t:
        relative = "relative_spread" in t
        spread = t["relative_spread"][regime] if relative else t["within"]
        condition_z = np.clip((z - t["offsets"][regime]) / spread, -9, 9)
        condition_z[:, t["columns"]] = 0
        mode = np.eye(len(t["conditions"]))[regime]
        z = (np.column_stack((condition_z, .72 * mode)) if relative
             else np.column_stack((z, condition_z, mode)))
    if "healthy_center" in t:
        deviation = original - t["healthy_center"][regime]
        axis = t["health_axis"][regime]
        progression = np.clip(np.sum(deviation * axis, axis=1), -4., 4.)
        magnitude = np.sqrt(np.sum(np.minimum(deviation ** 2, 20.) * np.abs(axis), axis=1))
        z = np.column_stack((z, progression, magnitude))
    if "contrast" in t:
        grouped = z.reshape(len(z), 16, 8)
        relative = grouped - np.median(grouped, axis=1, keepdims=True)
        z = np.column_stack((z, .75 * relative.reshape(len(z), 128)))
    if "rotation" in t:
        z = np.clip(z @ t["rotation"], -9, 9)
    return z


def kernel_basis(x, centers, pairs, bandwidth):
    distances = _distance(x, centers) / bandwidth
    cross = x[:, pairs[:, 0]] * x[:, pairs[:, 1]]
    return np.column_stack((
        np.ones(len(x)), .65 * x, .30 * np.tanh(x), .18 * np.clip(cross, -20, 20),
        1.65 * np.exp(-.40 * distances), np.exp(-1.35 * distances),
    ))


def regression_kernel(x, centers, bandwidth):
    distance = _distance(x, centers) / bandwidth
    product = (x @ centers.T) / x.shape[1]
    covariance = (.56 * np.exp(-.40 * distance) + .44 * np.exp(-1.8 * distance)
                  + .22 * product + .18 * product ** 2)
    return covariance, distance


def spectral_columns(x, axes):
    latent = np.clip(x @ axes, -4.0, 4.0)
    first, second = np.triu_indices(latent.shape[1])
    return np.column_stack((x, latent[:, first] * latent[:, second]))


def spectral_kernel_columns(x, axes, centers, bandwidth):
    distance = _distance(x @ axes, centers) / bandwidth
    return np.column_stack((np.exp(-.42 * distance), np.exp(-1.7 * distance)))


def evaluate_forest(x, t):
    values, nodes = t["values"], t["nodes"]
    roots, features, left, right = t["roots"], nodes[:, 0], nodes[:, 1], nodes[:, 2]
    prediction = np.empty(len(x))
    for first in range(0, len(x), 256):
        block = x[first:first + 256]
        index = np.broadcast_to(roots, (len(block), len(roots))).copy()
        rows = np.arange(len(block))[:, None]
        for _ in range(24):
            take_left = block[rows, features[index]] <= values[index]
            next_index = np.where(take_left, left[index], right[index])
            if np.array_equal(index, next_index):
                break
            index = next_index
        prediction[first:first + len(block)] = values[index].sum(axis=1)
    return prediction


class LearnedHead:
    """Verify checkpoints and predict without a dependency on the fitter."""

    def __init__(self, configuration, tensors):
        self.config = configuration
        self.tensors = tensors

    def validate(self, width, classes):
        c, t = self.config, self.tensors
        kind = c["kind"]
        if (kind not in ("kernel", "residual", "logistic", "histogram", "neural", "calibration",
                         "kernel_ridge", "prior_calibration", "spectral_ridge")
                or kind in ("residual", "histogram", "neural", "calibration", "kernel_ridge",
                            "spectral_ridge") and classes
                or kind == "prior_calibration" and not classes):
            raise ValueError("unknown learned correction")
        if not 0 < c["strength"] <= 1:
            raise ValueError("invalid correction strength")
        if set(c) != {"kind", "strength", "offset", "upper", "bandwidth"}:
            raise ValueError("invalid correction descriptor")
        if any(type(v) not in (int, float) or not math.isfinite(v)
               for k, v in c.items() if k != "kind") or c["upper"] < 0 or c["bandwidth"] <= 0:
            raise ValueError("invalid correction limits")
        if any(a.dtype.kind not in "fi" or not np.isfinite(a).all() for a in t.values()):
            raise ValueError("nonfinite or nonnumeric learned weights")
        if kind == "calibration":
            if set(t) != {"slope"} or t["slope"].shape != () or not .2 <= t["slope"] <= 4.:
                raise ValueError("invalid output calibration")
            return
        if kind == "prior_calibration":
            if set(t) != {"log_bias"} or t["log_bias"].shape != (classes,) or np.any(np.abs(t["log_bias"]) > 2):
                raise ValueError("invalid class calibration")
            return
        required = {"scale", "center", "spread"}
        if any(t[key].shape != (width,) for key in required) or (t["spread"] <= 0).any():
            raise ValueError("invalid fitted normalization")
        expanded = width
        groups = 1
        if "conditions" in t:
            required |= {"columns", "conditions", "offsets", "within"}
            columns, conditions = t["columns"], t["conditions"]
            groups = len(conditions)
            if (columns.ndim != 1 or columns.dtype.kind != "i"
                    or len(columns) < 1 or len(columns) > 6
                    or np.any((columns < 0) | (columns >= width))
                    or not 2 <= groups <= 6 or conditions.shape != (groups, len(columns))
                    or t["offsets"].shape != (groups, width) or t["within"].shape != (width,)
                    or np.any(t["within"] <= 0)):
                raise ValueError("invalid operating regimes")
            expanded = width * 2 + groups
            if "relative_spread" in t:
                required.add("relative_spread")
                if t["relative_spread"].shape != (groups, width) or np.any(t["relative_spread"] <= 0):
                    raise ValueError("invalid regime-specific scaling")
                expanded = width + groups
        if "healthy_center" in t:
            required |= {"healthy_center", "health_axis"}
            if any(t[key].shape != (groups, width) for key in ("healthy_center", "health_axis")):
                raise ValueError("invalid degradation embedding")
            expanded += 2
        if "contrast" in t:
            required.add("contrast")
            if width != 128 or expanded != width or t["contrast"].shape != () or t["contrast"] != 1:
                raise ValueError("invalid sensor contrast")
            expanded *= 2
        if "rotation" in t:
            required.add("rotation")
            matrix = t["rotation"]
            if matrix.ndim != 2 or matrix.shape[0] != expanded or not 1 <= matrix.shape[1] <= expanded:
                raise ValueError("invalid projection")
            expanded = matrix.shape[1]
        if kind == "kernel_ridge":
            required |= {"centers", "weights", "support_bounds"}
            centers, weights, bounds = t["centers"], t["weights"], t["support_bounds"]
            if (centers.ndim != 2 or not 2 <= len(centers) <= 900 or centers.shape[1] != expanded
                    or weights.shape != (len(centers),)
                    or bounds.shape != (2,) or not 0 <= bounds[0] < bounds[1]):
                raise ValueError("invalid supported kernel correction")
        elif kind == "spectral_ridge":
            required |= {"spectral_axes", "weights"}
            axes, weights = t["spectral_axes"], t["weights"]
            if axes.ndim != 2 or axes.shape[0] != expanded or not 1 <= axes.shape[1] <= min(expanded, 14):
                raise ValueError("invalid spectral projection")
            rank = axes.shape[1]
            parameters = expanded + rank * (rank + 1) // 2
            if "active_axes" in t:
                required |= {"active_axes", "active_centers"}
                active, centers = t["active_axes"], t["active_centers"]
                if (active.ndim != 2 or active.shape[0] != expanded or not 1 <= active.shape[1] <= 8
                        or centers.ndim != 2 or centers.shape[1] != active.shape[1]
                        or not 2 <= len(centers) <= 192):
                    raise ValueError("invalid active spectral support")
                parameters += 2 * len(centers)
            if weights.shape != (parameters,):
                raise ValueError("invalid spectral coefficients")
        elif kind == "neural":
            required |= {"w1", "b1", "w2", "b2", "w3", "b3", "response_scale"}
            hidden1, hidden2 = t["b1"].size, t["b2"].size
            shapes = {"w1": (expanded + 1, hidden1), "b1": (hidden1,),
                      "w2": (hidden1, hidden2), "b2": (hidden2,),
                      "w3": (hidden2, 1), "b3": (1,), "response_scale": ()}
            if (not 1 <= hidden1 <= 64 or not 1 <= hidden2 <= 64
                    or any(t[key].shape != shape for key, shape in shapes.items())
                    or t["response_scale"] <= 0):
                raise ValueError("invalid neural correction")
        elif kind != "histogram":
            required |= {"centers", "pairs", "weights"}
            centers, pairs, weights = t["centers"], t["pairs"], t["weights"]
            if (centers.ndim != 2 or not 1 <= len(centers) <= 384 or centers.shape[1] != expanded
                    or pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.dtype.kind != "i"
                    or len(pairs) > 120 or np.any((pairs < 0) | (pairs >= expanded))
                    or weights.shape != (1 + expanded * 2 + len(pairs) + len(centers) * 2, classes or 1)):
                raise ValueError("invalid kernel weights")
        else:
            required |= {"roots", "values", "nodes"}
            roots, values, nodes = t["roots"], t["values"], t["nodes"]
            if (roots.ndim != 1 or not 1 <= len(roots) <= 256 or roots.dtype.kind != "i"
                    or values.ndim != 1 or not 1 <= len(values) <= 28000
                    or nodes.shape != (len(values), 3) or nodes.dtype.kind != "i"
                    or np.any((roots < 0) | (roots >= len(values)))
                    or np.any((nodes[:, 0] < 0) | (nodes[:, 0] > expanded))):
                raise ValueError("invalid tree weights")
            indices = np.arange(len(values))[:, None]
            children = nodes[:, 1:]
            if np.any((children < indices) | (children >= len(values))):
                raise ValueError("invalid tree child links")
        if "route_coef" in t:
            required |= {"route_center", "route_spread", "route_coef"}
            if (t["route_center"].shape != (width,) or t["route_spread"].shape != (width,)
                    or np.any(t["route_spread"] <= 0) or t["route_coef"].shape != (2 * width + 1,)):
                raise ValueError("invalid drift router")
            if "route_bounds" in t:
                required.add("route_bounds")
                bounds = t["route_bounds"]
                if bounds.shape != (2,) or not 0 <= bounds[0] < bounds[1] <= 1:
                    raise ValueError("invalid routing threshold")
        if set(t) != required or sum(value.size for value in t.values()) >= 100000:
            raise ValueError("learned checkpoint exceeds parameter budget")

    def gate(self, x):
        strength = self.config["strength"]
        if "route_coef" not in self.tensors:
            return np.full(len(x), strength)
        z = np.clip((x - self.tensors["route_center"]) / self.tensors["route_spread"], -6., 6.)
        coef = self.tensors["route_coef"]
        width = z.shape[1]
        logit = z @ coef[1:width + 1] + np.minimum(z * z, 12.) @ coef[width + 1:] + coef[0]
        probability = 1. / (1. + np.exp(-np.clip(logit, -28., 28.)))
        low, high = self.tensors.get("route_bounds", (.23, .79))
        return strength * np.clip((probability - low) / (high - low), 0., 1.)

    def predict(self, x, parent, target_scale):
        strength = self.config["strength"]
        return (1 - strength) * parent + strength * self.response(x, parent, target_scale)

    def response(self, x, parent, target_scale):
        c, t = self.config, self.tensors
        if c["kind"] == "calibration":
            return np.clip(t["slope"] * parent + c["offset"], 0., c["upper"])
        if c["kind"] == "prior_calibration":
            adjusted = parent * np.exp(t["log_bias"])
            return adjusted / adjusted.sum(axis=1, keepdims=True)
        z = transform(x, t)
        if c["kind"] == "spectral_ridge":
            design = spectral_columns(z, t["spectral_axes"])
            if "active_axes" in t:
                local = spectral_kernel_columns(z, t["active_axes"], t["active_centers"], c["bandwidth"])
                design = np.column_stack((design, local))
            fit = c["offset"] + design @ t["weights"]
            return np.clip(fit, 0., c["upper"])
        if c["kind"] == "kernel_ridge":
            covariance, distance = regression_kernel(z, t["centers"], c["bandwidth"])
            prediction = c["offset"] + covariance @ t["weights"]
            low, high = t["support_bounds"]
            local_share = np.clip((high - distance.min(axis=1)) / (high - low), 0., 1.)
            anchor = .83 * c["offset"] + .17 * parent
            return np.clip(anchor + local_share * (prediction - anchor), 0., c["upper"])
        if c["kind"] == "neural":
            z = np.column_stack((z, parent / target_scale))
            z = np.tanh(z @ t["w1"] + t["b1"])
            z = np.tanh(z @ t["w2"] + t["b2"])
            fit = (z @ t["w3"] + t["b3"]) * t["response_scale"] + c["offset"]
        elif c["kind"] != "histogram":
            fit = kernel_basis(z, t["centers"], t["pairs"], c["bandwidth"]) @ t["weights"] + c["offset"]
        else:
            z = np.column_stack((z, parent / target_scale))
            fit = evaluate_forest(z, t)[:, None] + c["offset"]
        if parent.ndim == 1:
            if c["kind"] == "residual":
                fit[:, 0] += parent
            return np.clip(fit[:, 0], 0, c["upper"])
        if c["kind"] == "logistic":
            proba = np.exp(fit - fit.max(axis=1, keepdims=True))
        else:
            proba = np.maximum(fit, .001)
        proba /= proba.sum(axis=1, keepdims=True)
        return proba
