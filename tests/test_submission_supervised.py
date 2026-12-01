import sys
import time
from pathlib import Path

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "submission"))

from adaptive import Recipe
from baselines.data import flatten
from baselines.model import Model
from stage_gate import StageGate, platform_check
from rehearsal import Window, constrained_regression_weights, regression_blend_limit
from supervised import (
    fit_active_spectral, fit_condition_forest, fit_router, fit_spectral_ridge, fitted_heads, install,
    output_calibration,
)


def test_new_operating_range_updates_the_parent_and_survives_roundtrip(tmp_path):
    rng = np.random.default_rng(103)
    paths, _ = flatten({"features": [0., 0., 0.]})
    old = rng.normal(size=(180, 3))
    old_y = 45 + 7 * old[:, 0]
    parent = Model("regression", paths, [], old, old_y)
    parent.meta["profile"] = "C"
    parent.fit(old, old_y, 12)

    features = rng.normal(size=(670, 3))
    features[:, 0] = 90 + 6 * features[:, 0]
    labels = 80 + 2.9 * (features[:, 0] - 90) + 5. * features[:, 1]
    train = {"x": features[:480], "y": labels[:480], "ids": [f"t{i}" for i in range(480)]}
    validate = {"x": features[480:], "y": labels[480:], "ids": [f"v{i}" for i in range(190)]}
    assert np.unique(parent.normalized(validate["x"])[:, 0]).tolist() == [10.]
    heads = fitted_heads(parent, train, validate, [], Recipe("ridge", 1, .003),
                         "C", time.monotonic() + 45)
    head, steps = next(heads)
    child = install(parent, head, steps, .95)
    child.save(tmp_path / "candidate.npz")
    restored = Model.load(tmp_path / "candidate.npz")
    expected = child.predict(validate["x"])
    np.testing.assert_array_equal(restored.predict(validate["x"]), expected)
    assert restored.meta["steps"] > parent.meta["steps"]
    np.testing.assert_array_equal(restored.params["w1"], parent.params["w1"])
    assert parent.learned is None
    old_mse = np.mean((parent.predict(validate["x"]) - validate["y"]) ** 2)
    assert np.mean((expected - validate["y"]) ** 2) < .12 * old_mse


def test_rmse_recovery_can_correct_a_rul_underestimate():
    old = {"rmse": 36., "nasa_asymmetric_score": 6000., "overestimate_p95": 8.,
           "overestimate_p99": 35., "signed_bias": -27.}
    recovering = {"rmse": 19., "nasa_asymmetric_score": 7200., "overestimate_p95": 24.,
                  "overestimate_p99": 44., "signed_bias": -5.}
    bad = {**recovering, "nasa_asymmetric_score": 2e5, "overestimate_p99": 150.}
    gate = StageGate.__new__(StageGate)
    gate.profile, gate.metric, gate.direction, gate.objective = "C", "rmse", "lower", True
    assert gate._engine_guard(recovering, old) == "passed"
    assert gate._engine_guard(bad, old) != "passed"
    assert platform_check(gate, {"mae": 9.}, {"rmse": 36.}, None, None) == "candidate_metric_missing"


def test_drift_router_preserves_the_old_specialist(tmp_path):
    rng = np.random.default_rng(18)
    paths, _ = flatten({"features": [0., 0.]})
    old = rng.normal(size=(190, 2))
    current = rng.normal(size=(190, 2)) + [24., -12.]
    old_y = 34 + old[:, 0] * 3
    new_y = 88 + (current[:, 0] - 24) * 5
    old_ids, new_ids = [f"old-{i}" for i in range(190)], [f"current-{i}" for i in range(190)]
    parent = Model("regression", paths, [], old, old_y)
    parent.meta["profile"] = "C"
    recipe = Recipe("ridge", 1, .003)
    empty = {"ids": []}
    earlier = {"x": old, "y": old_y, "ids": old_ids}
    later = {"x": current, "y": new_y, "ids": new_ids}
    deadline = time.monotonic() + 45
    first, updates = next(fitted_heads(parent, earlier, empty, [], recipe, "C", deadline))
    parent = install(parent, first, updates, .95)
    old_window = Window("old", "v", "t", "selected", 1., old_ids, old, old_y, old, old_y)
    router, stats = fit_router(later, empty, [old_window], 10)
    assert router is not None and stats["current_covered"] >= .95
    fitted, updates = next(fitted_heads(parent, later, empty, [], recipe, "C", deadline))
    scoped = install(parent, fitted, updates, .98, router=router)
    np.testing.assert_array_equal(scoped.predict(old), parent.predict(old))
    assert np.mean((scoped.predict(current) - new_y) ** 2) < 25.
    scoped.save(tmp_path / "scoped.npz")
    reloaded = Model.load(tmp_path / "scoped.npz")
    np.testing.assert_array_equal(reloaded.predict(current), scoped.predict(current))
    np.testing.assert_array_equal(reloaded.predict(old), parent.predict(old))

    strength = np.float64(.46)
    mixed = install(parent, fitted, updates, strength, preserve_parent=True)
    anchor = parent.predict(current)
    native = parent.predict_normalized(parent.normalized(current))
    correction = fitted.response(current, native, parent.meta["target_scale"])
    np.testing.assert_allclose(mixed.predict(current), anchor + strength * (correction - anchor))

    calibration = output_calibration(mixed, later)
    anchor = mixed.predict(current)
    calibrated = install(mixed, calibration, 1, .94, preserve_parent=True)
    expected = anchor + .94 * (calibration.response(current, anchor, 1.) - anchor)
    np.testing.assert_allclose(calibrated.predict(current), expected)
    calibrated.save(tmp_path / "calibrated.npz")
    np.testing.assert_allclose(Model.load(tmp_path / "calibrated.npz").predict(current), expected)


def test_kernel_ridge_tapers_outside_training_support_and_roundtrips(tmp_path):
    rng = np.random.default_rng(1018)
    x = rng.normal(size=(350, 2))
    paths, _ = flatten({"features": [0., 0.]})
    labels = 42. + 3.5 * np.sin(x[:, 0]) + 5. * np.square(np.tanh(x[:, 1]))
    parent = Model("regression", paths, [], x, labels)
    parent.meta["profile"] = "C"
    train = {"x": x, "y": labels, "ids": [f"sample-{i}" for i in range(len(x))]}
    heads = fitted_heads(parent, train, {"ids": []}, (), Recipe("ridge", 1, .003),
                         "C", time.monotonic() + 45)
    fitted, steps = next((head, steps) for head, steps in heads if head.config["kind"] == "kernel_ridge")
    new = install(parent, fitted, steps, .95)
    tested = np.vstack((x[:10], [[30., -30.]]))
    new.save(tmp_path / "kernel-ridge.npz")
    restored = Model.load(tmp_path / "kernel-ridge.npz")
    np.testing.assert_array_equal(restored.predict(tested), new.predict(tested))
    expected_limit = .95 * .83 * fitted.config["offset"] + (.05 + .95 * .17) * parent.predict(tested[-1:])[0]
    assert abs(new.predict(tested[-1:])[0] - expected_limit) < 1e-8


def test_strength_limit_preserves_full_historical_rmse_points():
    rows = np.zeros((20, 2))
    y = np.full(20, 40.)
    archive = Window("old", "v", "t", "selected", 12., [], rows, y, rows, y)
    parent = y + 10.
    change = np.full(20, 10.)
    strength = regression_blend_limit([archive], parent, parent, change)
    assert abs(strength - ((12. / .95 - 10.) / 10.)) < 1e-9
    assert regression_blend_limit([archive], y + 20., y + 20., change) == 0.
    assert regression_blend_limit([archive], y + 20., y + 20., -change) == 1.


def test_spectral_ridge_recovers_a_quadratic_drift_and_restores(tmp_path):
    rng = np.random.default_rng(79)
    row = rng.normal(size=(980, 8))
    x = row @ rng.normal(size=(8, 24)) + .055 * rng.normal(size=(980, 24))
    y = np.maximum(0., 56 + row[:, 0] * 4 - row[:, 1] * row[:, 2] * 7 + row[:, 3] ** 2 * 3)
    paths, _ = flatten({"features": [0] * 24})
    parent = Model("regression", paths, [], x[:640], y[:640])
    parent.meta["profile"] = "C"
    train = {"x": x[:750], "y": y[:750]}
    fitted = fit_spectral_ridge(parent, train, "C")
    assert fitted is not None
    refined = fit_active_spectral(parent, train, fitted)
    assert refined is not None
    test = x[750:]
    original = np.mean((parent.predict(test) - y[750:]) ** 2)
    for name, head in (("spectral", fitted), ("spectral-active", refined)):
        model = install(parent, head, 1, .95, preserve_parent=True)
        checkpoint = tmp_path / f"{name}.npz"
        model.save(checkpoint)
        restored = Model.load(checkpoint)
        prediction = restored.predict(test)
        np.testing.assert_array_equal(prediction, model.predict(test))
        assert np.mean((prediction - y[750:]) ** 2) < .15 * original


def test_engine_condition_specialist_roundtrips(tmp_path):
    rng = np.random.default_rng(322)
    condition = rng.integers(0, 3, 900)
    health = rng.uniform(-2., 2., 900)
    sensors = rng.normal(size=(900, 21)) * .22
    sensors += 2.8 * condition[:, None]
    sensors[:, :9] += health[:, None] * np.linspace(.4, 1.7, 9)
    settings = np.eye(3)[condition] + .025 * rng.normal(size=(len(condition), 3))
    x = np.column_stack((sensors, settings))
    y = 58 - health * 12 + 3 * condition
    paths, _ = flatten({"sensors": [0.] * 21, "settings": [0.] * 3})
    parent = Model("regression", paths, [], x[:720], y[:720])
    parent.meta["profile"] = "C"
    head, steps = fit_condition_forest(parent, {"x": x[:720], "y": y[:720]})
    child = install(parent, head, steps, 1., preserve_parent=True)
    child.save(tmp_path / "condition.npz")
    values = Model.load(tmp_path / "condition.npz").predict(x[720:])
    np.testing.assert_allclose(values, child.predict(x[720:]))
    assert np.mean((values - y[720:]) ** 2) ** .5 < 5.


def test_joint_correction_improves_training_with_old_rmse_fixed():
    rows = np.zeros((24, 2))
    y = np.full(24, 40.)
    archive = Window("old", "v", "t", "selected", .95, [], rows, y, rows, y)
    corrections = np.tile([8., -8.], (24, 1))
    error = np.full(24, -10.)
    training = np.full((24, 2), 10.)
    weights = constrained_regression_weights([archive], y + 1., corrections, error, training)
    assert weights is not None and weights.sum() > .90
    assert np.max(np.square(1. + corrections @ weights)) <= 1. + 1e-6
    assert np.max(np.abs(error + training @ weights)) < 1.
