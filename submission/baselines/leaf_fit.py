"""Small residual trees using normalised sensor values and bounded leaf updates."""
import math
import time

import numpy as np

MAX_TREES = 30


def validate_trees(trees, width, task):
    if (task != "regression" or not isinstance(trees, list) or len(trees) > MAX_TREES
            or any(not isinstance(tree, list) or len(tree) != 8
                   or any(type(tree[i]) is not int or not 0 <= tree[i] < width for i in (0, 2))
                   or any(type(tree[i]) not in (float, int) or not math.isfinite(tree[i])
                          for i in (1, 3, 4, 5, 6, 7)) for tree in trees)):
        raise ValueError("invalid leaf residuals")


def compile_trees(trees):
    a = np.asarray(trees, dtype=np.float64)
    return a[:, (0, 2)].astype(np.intp), a[:, (1, 3)], a[:, 4:]


def evaluate_trees(x, indices, cuts, values):
    side1 = x[:, indices[:, 0]] > cuts[:, 0]
    side2 = x[:, indices[:, 1]] > cuts[:, 1]
    leaf = 2 * side1 + side2
    return values[np.arange(len(indices)), leaf].sum(axis=1)


def _best_partition(mask, wt, e, minimum):
    totals = mask @ wt
    left_sum = mask @ e
    rest, right_sum = wt.sum() - totals, e.sum() - left_sum
    sufficient = (totals >= minimum) & (rest >= minimum)
    scores = left_sum ** 2 / np.maximum(totals, 1e-8) + right_sum ** 2 / np.maximum(rest, 1e-8)
    scores[~sufficient] = -np.inf
    return scores


def fit_trees(parent, x, y, weights, profile, deadline):
    count = min(9, MAX_TREES - len(parent.meta.get("leaf_residuals", [])))
    if not count or len(x) < 80 or x.shape[1] > 80:
        return []
    if len(x) > 2600:
        rng = np.random.default_rng(parent.meta["seed"])
        chosen = np.sort(rng.choice(len(x), 2600, replace=False))
        x, y = x[chosen], y[chosen]
        weights = weights[chosen] if weights is not None else None
    _, prediction = parent.forward(x)
    target = (y - parent.meta["target_mean"]) / parent.meta["target_scale"]
    resid = target - prediction[:, 0]
    columns = np.repeat(np.arange(x.shape[1]), 7)
    quantiles = np.quantile(x, np.arange(1, 8) / 8, axis=0).T.ravel()
    mask = (x[:, columns].T > quantiles[:, None]).astype(np.float64)
    sample_weights = np.ones(len(x)) if weights is None else weights
    min_mass = max(10., .022 * sample_weights.sum())
    trees = []
    for _ in range(count):
        if time.monotonic() >= deadline:
            break
        robust = max(.35, 2.7 * float(np.median(np.abs(resid))))
        weight = sample_weights * np.minimum(1., robust / np.maximum(abs(resid), 1e-10))
        if profile == "C":
            weight *= 1. + .52 * (resid < 0)
        error = resid * weight
        gains = _best_partition(mask, weight, error, min_mass * 1.35)
        root = int(np.argmax(gains))
        if not math.isfinite(gains[root]):
            break
        high = mask[root].astype(bool)
        left, right = (_best_partition(mask, weight * partition, error * partition, min_mass)
                       for partition in (~high, high))
        second = int(np.argmax(left + right))
        if not math.isfinite(left[second] + right[second]):
            # Replicate a depth-one split as four leaves for vectorized inference.
            second = root
            leaf = high.astype(np.intp) * 3
            masses = np.bincount(leaf, weights=weight, minlength=4)
            sums = np.bincount(leaf, weights=error, minlength=4)
            value = .31 * np.clip(sums / (masses + min_mass * .65), -.9, .9)
            value[1], value[2] = value[0], value[3]
        else:
            leaf = 2 * high + mask[second].astype(np.intp)
            masses = np.bincount(leaf, weights=weight, minlength=4)
            sums = np.bincount(leaf, weights=error, minlength=4)
            value = .31 * np.clip(sums / (masses + min_mass * .65), -.9, .9)
        trees.append([int(columns[root]), float(quantiles[root]), int(columns[second]),
                      float(quantiles[second]), *value.tolist()])
        resid -= value[leaf]
    return trees
