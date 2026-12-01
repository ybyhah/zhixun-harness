from copy import deepcopy

import pytest

from contest_score import score_report, score_resources, score_task


def test_raw_negatives_remain_until_equal_weight_package_averaging():
    packages = {
        "A": {"stages": [{"id": f"s{i}", "baseline": .5, "reference": .75, "observed": x}
                         for i, x in enumerate((.5, .8))], "drift_events": [],
              "old_samples": [{"id": "s0", "then_model": .6, "final_model": .57}]},
        "B": {"stages": [{"id": "s0", "baseline": 100, "reference": 70, "observed": 91}],
              "drift_events": [], "old_samples": [{"id": "s0", "then_model": 6, "final_model": 5}]},
        "C": {"stages": [{"id": "s0", "baseline": 100, "reference": 80, "observed": 102}],
              "drift_events": [], "old_samples": [{"id": "s0", "then_model": 1, "final_model": 0}]},
    }
    result = score_report({"packages": packages, "resources": {
        "cpu_core_seconds": 3600, "gpu_seconds": 0, "settled_tokens": 0, "released_labels": 0,
    }, "peer_efficiencies": {}})
    assert result["points"]["drift_stream_points"] == pytest.approx(4.5)
    assert result["points"]["worst_stage_points"] == pytest.approx(.5)
    assert result["points"]["retention_points"] == pytest.approx(5)
    assert result["resource"]["reward"] == pytest.approx((.6 + .3 - .1) / 3)
    assert result["minimum_if_positive_reward"] == pytest.approx(16)


def test_recovery_uses_pre_drift_model_and_stops_at_next_event():
    data = {
        "stages": [{"id": f"s{i}", "baseline": 160, "reference": 40, "observed": x}
                   for i, x in enumerate((90, 101, 100, 130, 140, 160))],
        "drift_events": ["s1", "s3"],
        "old_samples": [{"id": "s0", "then_model": 90, "final_model": 95}],
    }
    result = score_task("B", data)
    assert result["recovery_events"][0]["recovery_stages"] == 2
    assert result["recovery_events"][0]["target"] == pytest.approx(100)
    assert result["recovery_events"][1]["recovery_stages"] is None
    assert result["recovery_points"] == pytest.approx(1.25)
    assert result["retention_points"] == pytest.approx(5 * (90 / 95) / .95)
    extra = deepcopy(data)
    extra["stages"][0]["reference"] = 160
    with pytest.raises(ValueError, match="reference"):
        score_task("B", extra)


def test_resource_keeps_best_peer_and_handles_ties_bounds_and_zero_reward():
    costs = {"cpu_core_seconds": 3600, "gpu_seconds": 0, "settled_tokens": 0, "released_labels": 0}
    peers = {str(k): [.05, (9 - k) / 10] for k in range(9)}
    assert score_resources(.95, costs, peers)["points"] == 5
    assert score_resources(.1, costs, peers)["points"] == 1
    tied = score_resources(.5, costs, {"one": [.3, .5], "two": [.6]})
    assert tied["rank"] == 2.5
    assert tied["points"] == 2
    assert score_resources(1e-12, costs, {})["points"] == 0
    assert score_resources(.5, costs, {})["points"] == 5
