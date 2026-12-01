"""Regressions in current-stage binding, selection and real SDK submission."""
from pathlib import Path
import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "submission"))
import contest_submission as cs
from adaptive import recipes
from baselines.model import Model
from stage_gate import Score, StageGate, platform_check, stage_parent_metrics, summary_metrics


def gate(profile, metric="rmse", direction="lower"):
    result = StageGate.__new__(StageGate)
    result.profile, result.metric, result.direction = profile, metric, direction
    result.cohorts = {}
    return result


def make_parent(receipt):
    return SimpleNamespace(artifact_id="parent", receipt=receipt)


def test_rejected_previous_candidate_is_never_a_current_parent_measurement():
    stale = {"summary": {"metrics": {"RMSE": 80}, "stage_id": "previous", "round_index": 2}}
    rnd = SimpleNamespace(frame={"current_validation": {"artifact_id": "rejected", "metrics": {"rmse": 40}}},
                          stage_id="new", round_index=3, parent=make_parent(stale))
    assert stage_parent_metrics(rnd, "sha256:current") == {}
    rnd.frame["current_validation"] = {
        "artifact_id": "parent", "metrics": {"RMSE": 95}, "validation_sha256": "sha256:current"}
    assert stage_parent_metrics(rnd, "sha256:current") == {"rmse": 95}
    rnd.frame["current_validation"]["round_index"] = 2
    assert stage_parent_metrics(rnd, "sha256:current") == {}


def test_parent_measurement_can_be_reused_for_the_same_frozen_projection():
    receipt = {"summary": {"metrics": {"rmse": 91}, "stage_id": "S2", "round_index": 3}}
    rnd = SimpleNamespace(frame={}, stage_id="S2", round_index=4, parent=make_parent(receipt))
    config = {"stage_id": "S2", "validation_sha256": "sha256:projection",
              "selected_source": "candidate", "selected_platform_metrics": {"rmse": 91}}
    history = [{"round_index": 3, "selected_artifact_id": "parent", "configuration": config}]
    assert stage_parent_metrics(rnd, "sha256:projection", history) == {"rmse": 91}
    assert stage_parent_metrics(rnd, "sha256:different", history) == {}
    history[0]["selected_artifact_id"] = "other"
    assert stage_parent_metrics(rnd, "sha256:projection", history) == {}


def test_missing_or_nonfinite_platform_result_cannot_promote():
    current, prior = Score({"rmse": 49}, {}), Score({"rmse": 50}, {})
    invalid = summary_metrics({"summary": {"metrics": {"RMSE": float("nan"), "MAE": True}}})
    assert invalid == {}
    assert platform_check(gate("B"), invalid, {}, current, prior) == "candidate_metric_missing"
    assert platform_check(gate("B"), {"rmse": 49}, {}, current, prior) == "paired_public"
    assert platform_check(gate("B"), {"rmse": 35}, {}, current, prior) == "platform_projection_mismatch"
    assert platform_check(gate("B"), {"rmse": 51}, {"rmse": 50}, current, prior) == "platform_main_metric_degraded"


def test_unpaired_summary_can_only_confirm_execution_for_robust_local_gain():
    rules = gate("B")
    parent = Score({"rmse": 100., "mae": 76.}, {"short_rul": 92., "long_rul": 112.})
    better = Score({"rmse": 85., "mae": 66.}, {"short_rul": 81., "long_rul": 111.})
    weak = Score({"rmse": 99., "mae": 74.}, {"short_rul": 90., "long_rul": 109.})
    assert platform_check(rules, {"rmse": 106.}, {}, better, parent) == "robust_unpaired_projection"
    assert platform_check(rules, {"rmse": 106.}, {}, weak, parent) == "platform_projection_mismatch"
    assert platform_check(rules, {"rmse": 106.}, {"rmse": 100.}, better, parent) == "platform_main_metric_degraded"


def test_engine_projection_mismatch_needs_improvement_across_blocks():
    rules = gate("C")
    rules.objective = True
    rules.y = np.linspace(20., 120., 120)
    parent = rules.score(rules.y + 22.)
    broad = rules.score(rules.y + 14.)
    concentrated = rules.score(rules.y + np.r_[np.full(30, 2.), np.full(90, 22.)])
    assert platform_check(rules, {"rmse": 78.}, {}, broad, parent) == "robust_public_disagreement"
    assert platform_check(rules, {"rmse": 78.}, {}, concentrated, parent) == "platform_projection_mismatch"
    assert platform_check(rules, {"rmse": 78.}, {"rmse": 50.}, broad, parent) == "platform_main_metric_degraded"


def test_receipt_can_include_display_names_and_numeric_value_objects():
    assert summary_metrics({
        "summary": {"metrics": {"sample_count": 220, "RMSE：均方根误差": {"value": 48.5, "unit": "cycles"}}},
        "metrics": {"MAE": 25.0},
    }) == {"rmse": 48.5, "mae": 25.0}


def test_large_trial_trace_fits_sdk_round_metadata():
    from contest_harness.round import _declaration

    trials = [{"gate": "main_metric_degraded", "metrics": {"blob": "x" * 600}} for _ in range(180)]
    trials.append({"gate": "passed", "metrics": {"rmse": 41.}})
    config = {"attempts": [{"arm": "kernel", "epochs": 1, "learning_rate": .003, "evaluations": trials}]}
    cs._fit_round_config(config)
    assert config["attempt_details_compacted"]
    assert config["attempts"][0]["evaluation_count"] == len(trials)
    assert config["attempts"][0]["evaluations"] == [trials[-1]]
    _declaration("test", "test", config, 42)


def test_checkpoint_interaction_changes_prediction_and_survives_loading(tmp_path):
    from baselines.data import flatten

    x = np.array([[0., 0.], [1., 1.], [-1., -1.], [1., -1.]])
    paths = flatten({"f": [0., 0.]})[0]
    model = Model("regression", paths, [], x, np.array([12., 16., 32., 9.]), hidden=4)
    before = model.predict(x)
    model.meta["sensor_interactions"] = [[0, 1, .5]]
    path = tmp_path / "interaction.npz"
    model.save(path)
    result = Model.load(path).predict(x)
    assert not np.allclose(result, before)
    np.testing.assert_allclose(result, model.predict(x))
    model.meta["sensor_interactions"] = [[0, 4, .5]]
    with pytest.raises(ValueError, match="invalid sensor interaction"):
        model.validate()


def test_local_residual_tapers_in_unknown_conditions_and_roundtrips(tmp_path):
    from baselines.data import flatten

    x = np.array([[0., 0.], [1., 1.], [-1., -1.], [1., -1.]])
    paths = flatten({"f": [0., 0.]})[0]
    parent = Model("regression", paths, [], x, np.array([20., 22., 18., 19.]), hidden=4)
    parent.params["w2"].fill(0.)
    parent.params["b2"].fill(0.)
    query = np.array([[0., 0.], [8., 8.]])
    before = parent.predict(query)
    parent.meta["local_projection_residuals"] = [{
        "center": [0., 0.], "axes": [[1., 0.], [0., 1.]], "weights": [0., 0., 0.],
        "linear": [0., 0.], "head": [0.] * 4, "bias": 2., "radius": 1.,
    }]
    path = tmp_path / "scoped.npz"
    parent.save(path)
    delta = Model.load(path).predict(query) - before
    assert delta[0] > delta[1] > 0


def test_projection_candidate_learns_a_shared_sensor_nonlinearity():
    import time
    from copy import deepcopy

    from baselines.data import flatten
    from baselines.projection import fit_regression, install_regression

    rng = np.random.default_rng(313)
    train, hold = rng.normal(size=(780, 4)), rng.normal(size=(240, 4))
    multiplier = lambda x: 15. + 3 * x[:, 0] * x[:, 1] + 2 * x[:, 2] ** 2
    model = Model("regression", flatten({"f": [0.] * 4})[0], [], train, multiplier(train), hidden=4)
    model.params["w2"].fill(0.)
    model.params["b2"].fill(0.)
    upgraded = deepcopy(model)
    fitted = fit_regression(model, model.normalized(train), multiplier(train), None, "B", time.monotonic() + 5)
    install_regression(upgraded, model, fitted, 1.)
    expected = multiplier(hold)
    assert np.mean((upgraded.predict(hold) - expected) ** 2) < .35 * np.mean((model.predict(hold) - expected) ** 2)


def test_paired_probe_still_rejects_clear_group_harm():
    rules = gate("B")
    covered = np.array([True] * 24 + [False] * 24)
    rules.cohorts = {"short_rul": covered}
    previous = Score({"rmse": 20., "mae": 16.}, {"short_rul": 10.}, np.full(48, 100.))
    candidate = Score({"rmse": 17., "mae": 13.}, {"short_rul": 11.}, np.full(48, 121.))
    assert rules.check(candidate, previous, improve=True) == "cohort_floor:short_rul"


def test_a_prevents_accuracy_regression_when_macro_f1_improves():
    classifier = gate("A", "macro_f1", "higher")
    prior = Score({"accuracy": .91, "macro_f1": .87}, {})
    candidate = Score({"accuracy": .89, "macro_f1": .90}, {})
    assert classifier.check(candidate, prior, improve=True) == "accuracy_floor"


def test_b_rejects_aggregate_improvement_that_hurts_short_rul_cohort():
    bearing = gate("B")
    prior = Score({"rmse": 300, "mae": 200}, {"short_rul": 140, "long_rul": 360})
    candidate = Score({"rmse": 280, "mae": 160}, {"short_rul": 155, "long_rul": 310})
    assert bearing.check(candidate, prior, improve=True) == "cohort_floor:short_rul"


def test_c_round9_pattern_vetoes_nasa_spike_even_when_rmse_improves():
    engine = gate("C")
    prior = Score({"rmse": 51.51, "mae": 37.75, "nasa_asymmetric_score": 3.97e9,
                   "overestimate_p95": 50}, {})
    candidate = Score({"rmse": 51.40, "mae": 37.20, "nasa_asymmetric_score": 9.96e9,
                       "overestimate_p95": 49}, {})
    assert engine.check(candidate, prior, improve=True) == "nasa_stability_veto"
    assert platform_check(engine, candidate.metrics, prior.metrics, candidate, prior) == "platform_nasa_asymmetric_score_floor"


def test_c_accepts_nasa_gain_at_equal_rmse_with_tail_protected():
    engine = gate("C")
    parent = Score({"rmse": 50., "mae": 40., "nasa_asymmetric_score": 1e8,
                    "overestimate_p95": 43.}, {})
    new = Score({"rmse": 50., "mae": 39., "nasa_asymmetric_score": 9e7,
                 "overestimate_p95": 40.}, {})
    assert engine.check(new, parent, improve=True) == "passed"


def test_c_keep_when_candidate_nasa_missing_or_tail_worsens():
    engine = gate("C")
    parent = Score({"rmse": 50., "mae": 40., "nasa_asymmetric_score": 1e8,
                    "overestimate_p95": 43.}, {})
    new = Score({"rmse": 49.5, "mae": 39., "nasa_asymmetric_score": 9e7,
                 "overestimate_p95": 46.}, {})
    assert engine.check(new, parent, improve=True) == "overestimate_tail"
    assert platform_check(engine, {"rmse": 49}, {}, new, parent) == "candidate_nasa_missing"


def test_c_permits_tail_rebalance_only_when_safe_recovery_is_measurable():
    engine = gate("C")
    parent = Score({"rmse": 7., "mae": 6., "nasa_asymmetric_score": 300.,
                    "overestimate_p95": 1.2, "signed_bias": -5.6}, {})
    recovered = Score({"rmse": 4.2, "mae": 3.2, "nasa_asymmetric_score": 176.,
                       "overestimate_p95": 6., "overestimate_p99": 9.},
                      {})
    assert engine.check(recovered, parent, improve=True) == "passed"
    unsafe = Score({**recovered.metrics, "overestimate_p99": 13}, {})
    assert engine.check(unsafe, parent, improve=True) == "overestimate_tail"


def test_historical_training_replay_keeps_evaluation_rows_out(tmp_path):
    from rehearsal import Window, learning_examples, load, save

    window = Window("S1", "v", "t", "previous", 1.0, ["allowed", "now-validation"],
                    np.array([[2.], [27.]], dtype=np.float32), np.array([2., 27.]),
                    np.array([[39.]], dtype=np.float32), np.array([39.]))
    save(tmp_path / "rehearsal.npz", [window], "run", "B")
    assert load(tmp_path, "another-run", "B", 1) == []
    loaded = load(tmp_path, "run", "B", 1)
    passthrough = SimpleNamespace(normalized=lambda x: x)
    features, labels, weights = learning_examples(
        passthrough, {"x": np.array([[1.]]), "y": np.array([1.])},
        {"ids": ["now-validation"]}, loaded)
    assert features.ravel().tolist() == [1.0, 2.0]
    assert labels.tolist() == [1.0, 2.0]
    assert weights[0] > weights[1] > 0


def test_platform_summary_is_never_train_answer_or_unbound_history():
    result = summary_metrics({"summary": {"metrics": {"Macro F1": .7, "RMSE": 12.,
                                                      "NASA asymmetric score": 2.5e6, "accuracy": 2}}})
    assert result == {"macro_f1": .7, "rmse": 12., "nasa_asymmetric_score": 2.5e6}


def test_skip_requires_measured_trials_and_identical_train_and_validation():
    config = {"policy_version": cs.POLICY_VERSION, "parent_artifact_id": "p",
              "experiment_status": "local_trials", "train_sha256": "t", "validation_sha256": "v",
              "platform_drift": {"status": "STABLE"}}
    history = [{"selected_artifact_id": "p", "configuration": dict(config)} for _ in range(2)]
    assert cs._eligible_skip(history, "p", "t", "v", 3, False)
    assert not cs._eligible_skip(history, "p", "t", "changed", 3, False)
    assert not cs._eligible_skip(history, "p", "changed", "v", 3, False)
    assert not cs._eligible_skip(history, "p", "t", "v", 2, False)
    assert not cs._eligible_skip(history, "p", "t", "v", 3, True)
    history[-1]["configuration"]["experiment_status"] = "training_skipped"
    assert not cs._eligible_skip(history, "p", "t", "v", 3, False)


def test_b_rejected_hyperparameters_are_not_repeated_on_identical_projection():
    history = [{"configuration": {"parent_artifact_id": "p", "train_sha256": "t",
                                  "attempts": [{"arm": "ridge", "epochs": 1, "learning_rate": .003}]}}]
    candidates = recipes("B", "ridge", 100, .003, history, "p", "t", explore=True)
    assert len(candidates) == 2
    assert all((r.arm, r.epochs, r.lr) != ("ridge", 1, .003) for r in candidates)
    assert all(1 <= r.epochs <= 3 for r in candidates)


def test_old_checkpoint_and_new_linear_residual_share_prediction_contract(tmp_path):
    from baselines.data import flatten

    paths = flatten({"f": [0.0, 0.0]})[0]
    x = np.array([[0., 0.], [1., 1.], [-1., -1.]])
    y = np.array([30., 40., 20.])
    model = Model("regression", paths, [], x, y, hidden=4)
    model.meta.update(profile="B", target_unit="minutes")
    path1, path2 = tmp_path / "old.npz", tmp_path / "new.npz"
    model.save(path1)
    assert "linear_residual" not in Model.load(path1).meta
    before = model.predict(x)
    model.meta["linear_residual"] = [1., .4]
    model.save(path2)
    migrated = Model.load(path2)
    assert not np.allclose(before, migrated.predict(x))
    np.testing.assert_allclose(model.predict(x), migrated.predict(x))


def test_predict_output_breaks_exact_top_tie(tmp_path, monkeypatch):
    from baselines.data import flatten

    paths = flatten({"f": 0})[0]
    model = Model("classification", paths, ["first", "second"],
                  np.array([[0.], [1.]]), np.array([0, 1]))
    model.params["w2"].fill(0.)
    model.params["b2"].fill(0.)
    path = tmp_path / "tie.npz"
    model.save(path)
    monkeypatch.setenv("CONTEST_ARTIFACT_PATH", str(path))
    result = cs.predict(SimpleNamespace(inputs={"f": 1.}, task="classification"), tmp_path)
    assert result[0]["score"] > result[1]["score"] and result[0]["label"] == "first"


def test_describe_train_and_predict_use_real_sdk_framing(tmp_path):
    report = tmp_path / "triplet.json"
    result = subprocess.run([sys.executable, str(ROOT / "scripts/local_sdk_test.py"),
                             "--rounds", "1", "--output", str(report)],
                            cwd=ROOT, text=True, capture_output=True, timeout=60,
                            env={**os.environ, "OPENBLAS_NUM_THREADS": "1"})
    assert result.returncode == 0, result.stdout + result.stderr
    import json
    data = json.loads(report.read_text())
    assert data["data"] == "synthetic_drift" and data["official_score"] is None
    for task in data["tasks"]:
        assert task["rounds"] == 1
        record = task["records"][0]
        config = record["configuration"]
        assert record["model_call_ids"] and config["report_evidence"]["hypothesis"]
        assert config["complete_loops_total"] == 1
        assert config["baseline_public_metrics"]
        assert record["selected_artifact_id"]


def test_bad_current_projection_retains_parent_with_real_round_ack(tmp_path):
    import local_sdk_test as smoke
    from baselines.data import flatten

    parent = tmp_path / "baseline"
    parent.mkdir()
    model = Model("regression", flatten({"f": 1.})[0], [],
                  np.array([[0.], [1.]]), np.array([10., 20.]))
    model.meta.update(profile="B", target_unit="minutes")
    model.save(parent / "checkpoint.npz")
    public = tmp_path / "public"
    public.mkdir()
    (public / "train.jsonl").write_text('{"id":"invalid","inputs":{"not_f":1},"answer":2}\n')
    identifier = "baseline-B"
    receipts = {identifier: smoke.descriptor(identifier, parent)}
    host = smoke.HarnessProcess(ROOT / "submission")
    profile = smoke.load_profile("B", ROOT / "submission")
    record, _ = smoke.rpc_train(host, profile, tmp_path, 1, identifier,
                               {identifier: parent}, receipts, [], None, public)
    assert record["selected_artifact_id"] == identifier
    assert record["configuration"]["experiment_status"] == "prepare_failed"
    assert record["configuration"]["report_evidence"]["candidate_count"] == 0
    assert len(record["model_call_ids"]) == 1
