"""Score locked, disjoint-machine replays; all measurements use the SDK entry."""
from argparse import ArgumentParser
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile

from contest_score import score_report
from local_sdk_test import ROOT, HarnessProcess, descriptor, evaluate, load_profile, rpc_train

CASES = {
    "machine": (72133, (0.45, 1.40, 1.55, -0.75, -0.62), False),
    "sensor": (89711, (0.55, -1.15, -1.25, 1.35, 1.40), True),
    "new_equipment": (124019, (0.68, -1.42, -1.12, 1.63, 1.28), False),
    "limited_labels": (170819, (-0.36, 1.55, 1.22, -1.14, -0.83), True),
    "held_out": (221333, (0.27, 1.36, 1.54, -.65, -.88), False),
    "regime_return": (282307, (.27, 2.08, 1.73, -1.59, .35), True),
    "sparse_switch": (322619, (.12, -1.58, -1.64, 1.77, 1.68), True),
    "projection_shift": (482731, (.24, 1.37, 1.44, -1.35, -.96), False),
}
SPLIT_SIZE = {"anchor": 4300, "train": 1100, "validation": 270, "judge": 340, "assessment": 480}


def population(key, seed, stage, split, case=None):
    import numpy as np

    profile = {"A": 0, "B": 1, "C": 2}[key]
    shape_seed = 19387 + profile * 120
    physical = np.random.default_rng(shape_seed)
    salt = {"anchor": 2, "train": 7, "validation": 11, "judge": 17, "assessment": 31}[split]
    rng = np.random.default_rng(seed + salt * 1979)
    n = SPLIT_SIZE[split]
    if split == "train" and case == "sparse_switch":
        n = 360 if key == "A" else 144
    elif split == "train" and case == "limited_labels" and key in "BC":
        n = 260
    groups = 20 if split == "anchor" else (14 if split == "train" else 7)
    unit = rng.integers(0, groups, n)
    unit_offset = rng.normal(0, 1, (groups, 4))[unit]
    z = rng.normal(size=(n, 8))
    ranges = {"anchor": -.05, "train": 0., "validation": .08, "judge": -.12, "assessment": -.21}
    z[:, 0] += ranges[split] + .1 * stage
    z[:, 1] += .38 * unit_offset[:, 0]
    process = rng.integers(0, 3, n)
    unseen_conditions = case in ("new_equipment", "held_out", "regime_return", "sparse_switch", "projection_shift")
    complex_regime = unseen_conditions or case == "limited_labels"
    if unseen_conditions and split in ("judge", "assessment"):
        process[:n // 2] = 2
    z[:, 2] += .2 * process
    if case == "projection_shift" and split in ("judge", "assessment") and key in ("B", "C"):
        # The independent device cohort has more observations early in life.
        # Its sensors and labels are both sampled from the shifted process.
        z[:, 0] += 1.04
        z[:, 3] += .48
    colored = np.tanh(z)
    if key == "A":
        offset = np.zeros_like(z)
        offset[:, 0] = ranges[split] + .1 * stage
        offset[:, 1] = .38 * unit_offset[:, 0]
        offset[:, 2] = .2 * process
        centers = physical.normal(0, 1, (6, 8))
        centers /= np.linalg.norm(centers, axis=1, keepdims=True)
        split_prior = ((.42, .19, .13, .11, .09, .06)
                       if case == "projection_shift" and split in ("judge", "assessment")
                       else (.24, .22, .17, .15, .13, .09))
        y = rng.choice(6, size=n, p=split_prior)
        z[:, :6] *= .73
        z += 2.20 * centers[y]
        map_ = physical.normal(0, 1, (8, 128)) / np.sqrt(8)
        x = z @ map_ + .45 * rng.normal(size=(n, 128))
        x[:, :48] += .42 * unit_offset @ physical.normal(0, .45, (4, 48))
        x[:, :60] = x[:, :60] * (1 + .20 * stage) + .47 * stage * physical.normal(size=60)
        x[:, 24:40] += .40 * stage * z[:, 2:3] * physical.normal(size=16)
        x[:, 70:76] += .32 * z[:, :6] ** 2
        oracle = np.zeros((n, 6))
        # A fixed experimental reference uses a clean projection of the latent
        # signal with independent noise. It only defines the scale of this replay.
        variance = np.ones(z.shape[1])
        variance[:6] = .73 ** 2
        offset[:, :6] *= .73
        estimate = z - offset
        distance = np.sum(((estimate[:, None, :] - 2.20 * centers[None, :, :]) ** 2)
                          / variance, axis=2)
        labels = np.argmin(distance, axis=1)
        oracle[np.arange(n), labels] = 1
        return x, y, oracle

    width, target_mean, target_scale = (34, 580, 122) if key == "B" else (24, 104, 23)
    map_ = physical.normal(0, 1, (8, width)) / np.sqrt(8)
    x = z @ map_ + .37 * rng.normal(size=(n, width))
    x[:, :8] += .27 * unit_offset @ physical.normal(0, .6, (4, 8))
    x[:, :3] = z[:, :3] + .32 * rng.normal(size=(n, 3))
    x[:, 3:7] = colored[:, 3:7] + .26 * rng.normal(size=(n, 4))
    if key == "B":
        machinery = (1.02 * z[:, 0] - .63 * z[:, 1] + .64 * z[:, 0] * np.tanh(z[:, 2])
                     + .44 * (z[:, 3] ** 2 - 1) + .31 * process + .30 * colored[:, 6])
        # Observed sensor drift and a smaller, partially unobservable shift in life.
        x[:, 0] += .34 * stage
        x[:, 15:22] *= 1 + .13 * stage
        machinery -= .24 * stage
        if complex_regime:
            machinery += .63 * np.tanh(1.4 * (z[:, 4] - z[:, 2])) * colored[:, 5]
    else:
        machinery = (.85 * z[:, 0] - .65 * z[:, 1] + .55 * z[:, 0] * np.tanh(z[:, 2])
                     + .37 * (z[:, 3] ** 2 - 1) + .40 * process * colored[:, 1] + .45 * colored[:, 6])
        x[:, 0] += .42 * stage
        x[:, 7:14] += .28 * stage
        x[:, -3:] = np.eye(3)[process] + .18 * rng.normal(size=(n, 3))
        machinery -= .31 * stage
        if complex_regime:
            machinery += .48 * colored[:, 3] * colored[:, 5] + .42 * (process == 2) * colored[:, 4]
    center = target_mean + target_scale * (machinery + (.18 if key == "B" else .25) * unit_offset[:, 2])
    y = np.maximum(0, center + target_scale * .23 * rng.normal(size=n))
    # Independent reference predictions from the noise-limited process model.
    reference = np.maximum(0, target_mean + target_scale * (machinery + .12 * rng.normal(size=n)))
    return x, y, reference


def write_data(path, x, y, classes, prefix):
    with path.open("w", encoding="utf-8") as stream:
        for i, (features, target) in enumerate(zip(x, y, strict=True)):
            row = {"id": f"{prefix}-{i}", "inputs": {"features": features.round(7).tolist()},
                   "answer": classes[int(target)] if classes else round(float(target), 7)}
            stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")


def simulated_case(root, key, profile, case):
    from baselines.train import train_run
    from stage_gate import StageGate

    seed, levels, _ = CASES[case]
    initial = root / "initial"
    train_path, val_path = root / "start-train.jsonl", root / "start-validation.jsonl"
    classes = profile["classes"]
    for path, split in ((train_path, "anchor"), (val_path, "validation")):
        x, y, _ = population(key, seed - 113, 0, split, case=case)
        write_data(path, x, y, classes, split)
    train_run(key, train_path, val_path, initial, epochs={"A": 30, "B": 30, "C": 30}[key])
    for path in initial.iterdir():
        path.chmod(0o644)

    metadata = []
    for i, level in enumerate(levels, 1):
        phase = root / f"S{i}"
        phase.mkdir()
        stage_id = f"S{i}"
        for split in ("train", "validation", "judge", "assessment"):
            x, y, reference = population(key, seed + i * 297, level, split, case=case)
            write_data(phase / f"{split}.jsonl", x, y, classes, f"{stage_id}-{split}")
            if split == "assessment":
                gate = StageGate.__new__(StageGate)
                gate.profile, gate.y, gate.classes, gate.cohorts = key, y, len(classes), {}
                evaluated = gate.score(reference).metrics
                if key == "A":
                    # A fixed deliberately demanding target avoids a near-zero
                    # denominator when a strong baseline ties the latent teacher.
                    evaluated["macro_f1"] = .95
                metadata.append(evaluated)
    (root / "reference.json").write_text(json.dumps(metadata), encoding="utf-8")


def build_fixture(root, case):
    for key in "ABC":
        location = root / case / key
        location.mkdir(parents=True, exist_ok=True)
        if (location / "reference.json").exists():
            continue
        profile = load_profile(key, ROOT / "submission")
        simulated_case(location, key, profile, case)
        print("created", case, key, flush=True)


def replay_task(runner, case, lab, workspace, key):
    phase_dir = lab / case / key
    profile = load_profile(key, runner.source)
    primary = "macro_f1" if key == "A" else "rmse"
    _, _, paired = CASES[case]
    ref = json.loads((phase_dir / "reference.json").read_text())
    original = phase_dir / "initial"
    parent = baseline_id = f"baseline-{key}"
    artifacts = {baseline_id: original}
    receipts = {baseline_id: descriptor(baseline_id, original)}
    history, stages, old_samples = [], [], []
    state = None
    cpu, labels = 0., 0
    for i, best in enumerate(ref, 1):
        name = f"S{i}"
        public = phase_dir / name
        assessed = public / "assessment.jsonl"
        # Expose a mount containing just public train and validation.
        train_mount = workspace / f"public-{key}-{i}"
        train_mount.mkdir()
        for field in ("train", "validation"):
            src = public / f"{field}.jsonl"
            shutil.copyfile(src, train_mount / src.name)
        judge = public / "judge.jsonl"
        for name_of_projection in ("train.jsonl", "validation.jsonl"):
            with (train_mount / name_of_projection).open("rb") as projection:
                labels += sum(1 for _ in projection)
        baseline = evaluate(runner, original, assessed, profile)[primary]
        for j in (1, 2):
            round_index = 2 * (i - 1) + j
            slot = workspace / f"{key}-{round_index}"
            slot.mkdir()
            start = os.times()
            record, state = rpc_train(runner, profile, slot, round_index, parent, artifacts, receipts,
                                      history, state, train_mount, stage_id=name, judge=judge, compare_parent=paired)
            end = os.times()
            cpu += end.children_user + end.children_system - start.children_user - start.children_system
            history.append(record)
            parent = record["selected_artifact_id"]
        observed = evaluate(runner, artifacts[parent], assessed, profile)[primary]
        stages.append({"id": name, "baseline": baseline, "reference": best[primary], "observed": observed})
        if i < len(ref):
            old_samples.append({"id": name, "then_model": observed})
    for row in old_samples:
        path = phase_dir / row["id"] / "assessment.jsonl"
        row["final_model"] = evaluate(runner, artifacts[parent], path, profile)[primary]
    return {"stages": stages, "old_samples": old_samples, "drift_events": ["S2", "S4"]}, history, {
        "cpu_core_seconds": max(0., cpu), "gpu_seconds": 0, "released_labels": labels,
        "settled_tokens": sum(r["simulated_settled_tokens"] for r in history),
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--fixture", required=True, type=Path)
    parser.add_argument("--build-fixture", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--submission-dir", type=Path, default=ROOT / "submission")
    parser.add_argument("--rootfs", type=Path)
    args = parser.parse_args()
    if args.build_fixture:
        build_fixture(args.fixture.resolve(), args.case)
        return
    if not args.output:
        parser.error("--output is required for a replay")
    runner = HarnessProcess(args.submission_dir.resolve(), rootfs=args.rootfs)
    runner.describe()
    packages, histories, ledger = {}, {}, []
    with tempfile.TemporaryDirectory(prefix="industrial-test-") as temp:
        for key in "ABC":
            package, records, cost = replay_task(runner, args.case, args.fixture.resolve(), Path(temp), key)
            packages[key], histories[key] = package, records
            ledger.append(cost)
            print(f"{args.case} {key}: 10/10", flush=True)
    result = {"case": args.case, "packages": packages, "rounds": histories,
              "resources": {k: math.fsum(row[k] for row in ledger) for k in ledger[0]},
              "peer_efficiencies": {}, "official_score": None}
    try:
        result["score"] = score_report(result)
    except ValueError as exc:
        result["score_issue"] = str(exc)
    args.output.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
    print(result.get("score", {}).get("points") or result.get("score_issue"), flush=True)


if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = os.environ["BASELINE_CPU_THREADS"] = "1"
    sys.path.insert(0, str(ROOT / "submission"))
    main()
