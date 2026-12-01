#!/usr/bin/env python3
"""Apply the published score to a reproducible, isolated five-stage benchmark."""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import tempfile

from contest_score import score_report
from local_sdk_test import (
    ROOT, HarnessProcess, descriptor, evaluate, generate, load_profile, rpc_train,
)

# Frozen before scoring. Each group contains two calls to train, one scored
# stage end, and a holdout the contestants never receive.
SCENARIOS = {
    "development": {"seed_offset": 4100, "levels": (1, 3, 3, 2, 2), "regime": True},
    "confirmation": {"seed_offset": 13617, "levels": (1, 3, 3, 1, 1), "regime": True},
    "unobserved_regime": {"seed_offset": 15211, "levels": (1, 3, 3, 1, 1), "regime": False},
}
DRIFT_STARTS = ["S2", "S4"]


def _score(profile, predicted, expected):
    from stage_gate import StageGate

    gate = StageGate.__new__(StageGate)
    gate.profile, gate.y, gate.classes, gate.cohorts = (
        profile["profile"], expected, len(profile["classes"]), {})
    return gate.score(predicted).metrics


def _reference(profile, public, shadow):
    """Fixed independent reference fitted only on the current public train split."""
    from baselines.data import read_dataset
    import numpy as np

    key, task, classes = (profile[k] for k in ("profile", "task", "classes"))
    training = read_dataset(public / "train.jsonl", task, classes)
    testing = read_dataset(shadow, task, classes)
    x, y = training["x"], training["y"]
    center = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), 1e-6)
    x, vx = (x - center) / scale, (testing["x"] - center) / scale
    if key == "B":
        x, vx = np.column_stack((x, np.abs(x))), np.column_stack((vx, np.abs(vx)))
    x, vx = np.column_stack((x, np.ones(len(x)))), np.column_stack((vx, np.ones(len(vx))))
    if task == "classification":
        target = np.eye(len(classes))[y]
        coef = np.zeros((x.shape[1], len(classes)))
        for _ in range(180):
            scores = x @ coef
            scores = np.exp(scores - scores.max(axis=1, keepdims=True))
            prob = scores / scores.sum(axis=1, keepdims=True)
            penalty = .004 * coef
            penalty[-1] = 0
            coef -= .5 * ((x.T @ (prob - target)) / len(x) + penalty)
        prediction = vx @ coef
    else:
        gram = x.T @ x
        diagonal = .012 if key == "B" else .008
        gram.flat[::gram.shape[0] + 1] += diagonal * len(x)
        gram[-1, -1] -= diagonal * len(x)
        coef = np.linalg.solve(gram, x.T @ y)
        prediction = np.maximum(0, vx @ coef)
    return _score(profile, prediction, testing["y"])


def _run_task(runner, key, scenario, base):
    from baselines.train import train_run

    task = load_profile(key, runner.source)
    path = base / key
    path.mkdir()
    fit = path / "initial-data"
    generate(fit, task, 0, seed_offset=scenario["seed_offset"], observed_regime=scenario["regime"])
    initial = path / "initial-model"
    train_run(key, fit / "train.jsonl", fit / "validation.jsonl", initial,
              epochs=12 if key == "A" else (8 if key == "B" else 10))
    for file in initial.iterdir():
        file.chmod(0o644)
    baseline_id = f"baseline-{key}"
    parent = baseline_id
    artifacts = {baseline_id: initial}
    receipts = {baseline_id: descriptor(baseline_id, initial)}
    state, history, scored, old = None, [], [], []
    round_number, labels, tokens, cpu = 0, 0, 0, 0.0
    main = "macro_f1" if key == "A" else "rmse"
    for index, level in enumerate(scenario["levels"], 1):
        name = f"S{index}"
        public = path / f"public-{name}"
        held = path / f"held-{name}"
        offset = scenario["seed_offset"] + 173 * index
        generate(public, task, level, seed_offset=offset, observed_regime=scenario["regime"])
        generate(held, task, level, seed_offset=offset, observed_regime=scenario["regime"], held_out=True)
        shadow = held / "test.jsonl"
        # A newly supplied public projection releases each of its labels once.
        for file in public.glob("*.jsonl"):
            with file.open() as stream:
                labels += sum(1 for line in stream if line.strip())
        baseline = evaluate(runner, initial, shadow, task)
        reference = _reference(task, public, shadow)
        for _ in range(2):
            round_number += 1
            round_path = path / f"round-{round_number}"
            round_path.mkdir()
            start = os.times()
            record, state = rpc_train(runner, task, round_path, round_number,
                                      parent, artifacts, receipts, history, state, public, stage_id=name)
            end = os.times()
            cpu += (end.children_user + end.children_system) - (start.children_user + start.children_system)
            history.append(record)
            parent = record["selected_artifact_id"]
            tokens += record["simulated_settled_tokens"]
        start = os.times()
        actual = evaluate(runner, artifacts[parent], shadow, task)
        end = os.times()
        cpu += (end.children_user + end.children_system) - (start.children_user + start.children_system)
        scored.append({"id": name, "round_end": round_number,
                       "baseline": baseline[main], "reference": reference[main], "observed": actual[main],
                       "selected_artifact_id": parent, "evaluation_metrics": actual})
        old.append((name, actual[main], shadow))
    retention = []
    for name, then, shadow in old[:-1]:
        start = os.times()
        final = evaluate(runner, artifacts[parent], shadow, task)[main]
        end = os.times()
        cpu += (end.children_user + end.children_system) - (start.children_user + start.children_system)
        retention.append({"id": name, "then_model": then, "final_model": final})
    return {"stages": scored, "drift_events": list(DRIFT_STARTS), "old_samples": retention}, {
        "cpu_core_seconds": max(0.0, cpu), "gpu_seconds": 0,
        "settled_tokens": tokens, "released_labels": labels}, history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=SCENARIOS, default="confirmation")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--peers", type=Path, help="optional simulated team IDs and raw efficiency runs")
    parser.add_argument("--image", help="loaded Docker image name")
    parser.add_argument("--rootfs", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--submission-dir", type=Path, default=ROOT / "submission", help=argparse.SUPPRESS)
    args = parser.parse_args()
    os.environ["OPENBLAS_NUM_THREADS"] = os.environ["BASELINE_CPU_THREADS"] = "1"
    sys.path.insert(0, str(ROOT / "submission"))
    runner = HarnessProcess(args.submission_dir.resolve(), args.image, args.rootfs)
    runner.describe()
    packages, ledger, rounds = {}, [], {}
    with tempfile.TemporaryDirectory(prefix="zhixun-frozen-") as temp:
        for key in "ABC":
            package, resource, records = _run_task(runner, key, SCENARIOS[args.scenario], Path(temp).resolve())
            packages[key], rounds[key] = package, records
            ledger.append(resource)
            print(f"{key}: 10 rounds, measured ends at 2/4/6/8/10", flush=True)
    result = {
        "data": f"synthetic_frozen_{args.scenario}", "official_score": None,
        "scenario": SCENARIOS[args.scenario], "driver": "local_stub",
        "resources": {field: math.fsum(row[field] for row in ledger) for field in ledger[0]},
        "peer_efficiencies": json.loads(args.peers.read_text()) if args.peers else {},
        "packages": packages, "rounds": rounds,
    }
    result["score"] = score_report(result)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    score = result["score"]
    print(json.dumps({"score": score["total"], "points": score["points"],
                      "worst_resource_rank_total": score["minimum_if_positive_reward"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
