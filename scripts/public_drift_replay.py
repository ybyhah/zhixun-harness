"""Compare stage checkpoints on separate gas blocks, bearings and engines."""

from argparse import ArgumentParser
import io
import json
from pathlib import Path
import sys
import tempfile
import zipfile

from local_sdk_test import ROOT, HarnessProcess, descriptor, evaluate, load_profile, rpc_train

sys.path.insert(0, str(ROOT / "submission"))


def _gas_archive(path):
    import numpy as np
    from sklearn.datasets import load_svmlight_file

    with zipfile.ZipFile(path) as dataset:
        for index in range(1, 11):
            name = next(name for name in dataset.namelist() if name.endswith(f"/batch{index}.dat"))
            x, y = load_svmlight_file(io.BytesIO(dataset.read(name)), n_features=128)
            # Consecutive blocks stay together so that repetitions close in the
            # acquisition sequence do not land on both sides of the split.
            yield x.toarray(), y.astype(int) - 1, np.arange(len(y)) // 12


def _engine_archive(path):
    import numpy as np

    for fd in (1, 3, 2, 4):
        rows = np.loadtxt(path / f"train_FD{fd:03}.txt")
        unit, cycles = rows[:, 0].astype(int), rows[:, 1].astype(int)
        ends = np.zeros(unit.max() + 1)
        np.maximum.at(ends, unit, cycles)
        # Thin complete trajectories for a predictable CPU budget. Split by
        # engine, and keep only the authorized sensor and setting features.
        selected = (cycles - 1) % 7 == 0
        y = (ends[unit] - cycles)[selected]
        yield rows[selected][:, [*range(5, 26), *range(2, 5)]], y, unit[selected]


def _bearing_archive(path):
    import numpy as np

    with np.load(path, allow_pickle=False) as data:
        x, y, bearings = data["X"], data["y"], data["bearing"]
    for condition in "123":
        take = np.char.startswith(bearings, condition + "_")
        if len(np.unique(bearings[take])) < 5:
            raise ValueError("bearing validation requires five separate bearings per condition")
        yield x[take], y[take], bearings[take]


def _split(block, seed):
    import numpy as np

    x, y, groups = block
    ids = np.unique(groups)
    ids = np.random.default_rng(seed).permutation(ids)
    n = len(ids)
    indices = np.split(ids, [max(1, n * 58 // 100), n * 73 // 100, n * 86 // 100])
    return [(x[take], y[take]) for take in (np.isin(groups, part) for part in indices)]


def _write_rows(path, x, y, key, classes, prefix):
    with path.open("w", encoding="utf-8") as stream:
        for i, (values, label) in enumerate(zip(x, y, strict=True)):
            inputs = ({"features": values.tolist()} if key in ("A", "B") else
                      {"sensors": values[:21].tolist(), "settings": values[21:].tolist()})
            row = {"id": f"{prefix}-{i}", "inputs": inputs,
                   "answer": classes[int(label)] if classes else float(label)}
            stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")


def _fixture(root, key, raw, split_seed):
    import numpy as np
    from baselines.train import train_run

    if (root / key / "initial" / "checkpoint.npz").exists():
        return
    readers = {"A": _gas_archive, "B": _bearing_archive, "C": _engine_archive}
    data = list(readers[key](raw))
    profile = load_profile(key, ROOT / "submission")
    classes = profile["classes"]
    lab = root / key
    lab.mkdir(parents=True, exist_ok=True)
    stages = [_split(block, split_seed + i * 10003) for i, block in enumerate(data)]
    if key == "A":
        stages = [[(np.concatenate([a[0], b[0]]), np.concatenate([a[1], b[1]]))
                   for a, b in zip(stages[i], stages[i + 1], strict=True)] for i in range(0, 10, 2)]
    elif key == "B":
        mixture = [
            (np.concatenate([part[j][0] for part in stages]),
             np.concatenate([part[j][1] for part in stages])) for j in range(4)
        ]
        first_two = [
            (np.concatenate([part[j][0] for part in stages[:2]]),
             np.concatenate([part[j][1] for part in stages[:2]])) for j in range(4)
        ]
        stages = [stages[0], first_two, stages[1], stages[2], mixture]
    else:
        # Revisit a mixture of conditions while keeping the original role of
        # every engine throughout the replay.
        stages.append([
            (np.concatenate([part[j][0][::3] for part in stages]),
             np.concatenate([part[j][1][::3] for part in stages])) for j in range(4)
        ])
    for i, stage in enumerate(stages, 1):
        loc = lab / f"S{i}"
        (loc / "public").mkdir(parents=True, exist_ok=True)
        for part, (x, y) in zip(("public/train", "public/validation", "judge", "assessment"), stage, strict=True):
            _write_rows(loc / f"{part}.jsonl", x, y, key, classes, f"{key}-{i}-{part}")
    initial = _split(data[0], split_seed)
    x, y = initial[0]
    vx, vy = initial[1]
    _write_rows(lab / "initial-train.jsonl", x, y, key, classes, f"{key}-init-tr")
    _write_rows(lab / "initial-validation.jsonl", vx, vy, key, classes, f"{key}-init-va")
    train_run(key, lab / "initial-train.jsonl", lab / "initial-validation.jsonl",
              lab / "initial", epochs=25 if key == "A" else 15)


def replay(runner, key, lab, work, *, compare_parent=True):
    location = lab / key
    profile = load_profile(key, runner.source)
    parent = baseline = f"baseline-{key}"
    artifacts = {parent: location / "initial"}
    receipts = {parent: descriptor(parent, artifacts[parent])}
    state, history, results = None, [], []
    for stage in range(1, 6):
        name = f"S{stage}"
        stage_data = location / name
        for index in (2 * stage - 1, 2 * stage):
            slot = work / f"{key}-{index}"
            slot.mkdir()
            record, state = rpc_train(runner, profile, slot, index, parent, artifacts, receipts,
                                      history, state, stage_data / "public", stage_id=name,
                                      judge=stage_data / "judge.jsonl", compare_parent=compare_parent)
            history.append(record)
            parent = record["selected_artifact_id"]
        assessment = stage_data / "assessment.jsonl"
        results.append({
            "stage": name, "selected_artifact_id": parent,
            "baseline": evaluate(runner, artifacts[baseline], assessment, profile),
            "selected": evaluate(runner, artifacts[parent], assessment, profile),
        })
    for row in results:
        assessment = location / row["stage"] / "assessment.jsonl"
        row["final"] = evaluate(runner, artifacts[parent], assessment, profile)
    return {"stages": results, "rounds": history}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", required=True, type=Path)
    parser.add_argument("--gas", type=Path)
    parser.add_argument("--bearings", type=Path)
    parser.add_argument("--engines", type=Path)
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--split-seed", type=int, default=1919)
    parser.add_argument("--unpaired-host", action="store_true",
                        help="return candidate receipts without a same-stage parent metric")
    parser.add_argument("--tasks", default="AC", choices=("A", "B", "C", "AC", "ABC"))
    parser.add_argument("--submission-dir", type=Path, default=ROOT / "submission")
    parser.add_argument("--rootfs", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    lab = args.fixture.resolve()
    if args.build:
        for key in args.tasks:
            raw = {"A": args.gas, "B": args.bearings, "C": args.engines}[key]
            if raw is None:
                parser.error(f"missing public data for {key}")
            _fixture(lab, key, raw, args.split_seed)
        return
    if args.output is None:
        parser.error("--output is required for a replay")
    runner = HarnessProcess(args.submission_dir.resolve(), rootfs=args.rootfs)
    runner.describe()
    with tempfile.TemporaryDirectory(prefix="public-drift-") as temp:
        result = {key: replay(runner, key, lab, Path(temp), compare_parent=not args.unpaired_host)
                  for key in args.tasks}
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
