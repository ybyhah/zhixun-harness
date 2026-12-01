#!/usr/bin/env python3
"""Run real workspace-v2 SDK RPCs with a local test host and CPU training."""
import argparse
import base64
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from threading import Timer
import time

ROOT = Path(__file__).resolve().parents[1]
SDK = ROOT / "contest-harness-sdk-1.0.2"
MODEL_NAME = "stub:local-model"
OP_NAMES = {
    "A": "cpu-a-guide-20261110-v1",
    "B": "cpu-b-rul-20261110-v1",
    "C": "cpu-c-guide-20261110-v1",
}


def sha(raw):
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def load_profile(key, submission):
    return json.loads((submission / "baselines/configs" / (key + ".json")).read_text())


def generate(root, profile, stage, *, held_out=False, seed_offset=0, observed_regime=False):
    import numpy as np

    key = profile["profile"]
    rng = np.random.default_rng(22031 + 31 * stage + seed_offset + (100 if held_out else 0))
    splits = ("test",) if held_out else ("train", "validation")
    root.mkdir(parents=True, exist_ok=True)
    for name in splits:
        n = 1800 if name == "train" else 480
        size = {"A": 128, "B": 34, "C": 24}[key]
        features = rng.normal(size=(n, size))
        if key == "A":
            logits = features[:, :6] + .55 * features[:, 6:12]
            logits[:, 0] += .35
            logits[:, 5] -= .40
            labels = np.asarray(profile["classes"])[logits.argmax(axis=1)]
            features[:, :3] += stage * .08
        elif key == "B":
            labels = np.maximum(0, 550 - 150 * features[:, 0] + 125 * features[:, 1]
                                + 85 * np.abs(features[:, 2]) - 46 * stage
                                + rng.normal(0, 16, n))
            features[:, 0] += stage * .18
        else:
            labels = np.maximum(0, 100 - 31 * features[:, 0] + 26 * features[:, 1]
                                + 8 * features[:, 2] - 7 * stage
                                + rng.normal(0, 4, n))
            features[:, 0] += stage * .08
        if observed_regime and key in ("B", "C"):
            # A noisy operating-setting signal measured independently of RUL.
            # Hidden rows and their input noise are generated separately.
            features[:, -1] = 1.15 * stage + .32 * features[:, -1]
        if held_out:
            features[:, :3] += .035
        with (root / (name + ".jsonl")).open("w", encoding="utf-8") as stream:
            for index, (x, y) in enumerate(zip(features, labels)):
                row = {"id": f"{name}-{index}", "inputs": {"features": x.round(7).tolist()},
                       "answer": str(y) if key == "A" else round(float(y), 7)}
                stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")


def descriptor(identifier, directory):
    files = []
    for path in sorted(directory.iterdir()):
        raw = path.read_bytes()
        files.append({"path": path.name, "size_bytes": len(raw), "sha256": sha(raw)})
    artifact = {"checkpoint_paths": ["checkpoint.npz"], "code_paths": [],
                "predict_argv": ["python3", "/app/harness.py", "predict"]}
    return {"artifact_id": identifier, "artifact": artifact, "files": files,
            "artifact_sha256": sha(json.dumps({"files": files, "artifact": artifact},
                                              sort_keys=True, separators=(",", ":")).encode())}


def upload(files, target):
    target.mkdir()
    for item in files:
        path = Path(item["path"])
        assert len(path.parts) == 1 and path.name == item["path"]
        raw = base64.b64decode(item["data_base64"], validate=True)
        (target / path).write_bytes(raw)


class HarnessProcess:
    def __init__(self, source, image=None, rootfs=None):
        self.source, self.image, self.rootfs = source, image, rootfs
        self.sandbox = bool(image or rootfs)
        self.env = {**os.environ, "CONTEST_SUBMISSION": "contest_submission",
                    "PYTHONPATH": os.pathsep.join(map(str, [source, SDK])),
                    "PYTHONDONTWRITEBYTECODE": "1", "BASELINE_CPU_THREADS": "1",
                    "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}

    def command(self, action, *, work=None, public=None, parent=None, state=None, artifact=None):
        if self.sandbox:
            env = {}
            mounts = [(public, "/data", False), (parent, "/previous", False), (state, "/state", False),
                      (work, "/workspace", True), (artifact, "/model", False)]
            if artifact:
                env["CONTEST_ARTIFACT_PATH"] = "/model/checkpoint.npz"
            if self.image:
                command = ["docker", "run", "--rm", "-i", "--network", "none", "--cpus", "4", "--memory", "8g"]
                if work is not None:
                    # A user-supplied host temp directory must be writable for the image UID.
                    work.chmod(0o777)
                for local, remote, writable in mounts:
                    if local is not None:
                        command.extend(["-v", f"{local}:{remote}:{'rw' if writable else 'ro'}"])
                for key, val in env.items():
                    command.extend(["-e", f"{key}={val}"])
                return command + [self.image, action], self.env
            command = ["bwrap", "--die-with-parent", "--unshare-user", "--unshare-pid",
                       "--uid", "65534", "--gid", "65534",
                       "--ro-bind", str(self.rootfs), "/", "--dev", "/dev", "--proc", "/proc",
                       "--tmpfs", "/tmp", "--clearenv", "--setenv", "PATH", "/usr/local/bin:/usr/bin:/bin",
                       "--setenv", "BASELINE_CPU_THREADS", "1", "--setenv", "PYTHONUNBUFFERED", "1",
                       "--setenv", "PYTHONDONTWRITEBYTECODE", "1", "--chdir", "/app"]
            for key, value in env.items():
                command.extend(["--setenv", key, value])
            for local, remote, writable in mounts:
                if local is not None:
                    command.extend(["--bind" if writable else "--ro-bind", str(local), remote])
            return command + ["--", "python3", "/app/harness.py", action], self.env
        if action == "train":
            return [sys.executable, str(Path(__file__).resolve()), "--round-child", str(parent)], {
                **self.env, "CONTEST_WORK": str(work)}
        env = {**self.env, "CONTEST_ARTIFACT_PATH": str(artifact / "checkpoint.npz")} if artifact else self.env
        return [sys.executable, str(SDK / "template/harness.py"), action], env

    def describe(self):
        command, env = self.command("describe")
        out = subprocess.run(command, env=env, check=True, capture_output=True, text=True, timeout=30)
        reply = json.loads(out.stdout)
        assert reply["sdk_version"] == "1.0.2" and reply["protocol"] == "contest.harness.workspace.v2"
        assert set(reply["tasks"]) == {"classification", "regression"}
        return reply

    def predict(self, directory, data, profile):
        import numpy as np

        command, env = self.command("predict", artifact=directory.resolve())
        requests = (json.dumps({"task": profile["task"], "inputs": json.loads(line)["inputs"]})
                    for line in data.read_text().splitlines() if line.strip())
        result = subprocess.run(command, env=env, input="\n".join(requests) + "\n", capture_output=True,
                                check=True, text=True, timeout=30)
        replies = [json.loads(line)["outputs"] for line in result.stdout.splitlines()]
        if profile["task"] == "classification":
            return np.asarray([[{x["label"]: x["score"] for x in row}.get(label, 0.0)
                                for label in profile["classes"]] for row in replies])
        return np.asarray([row["value"] for row in replies])


def rpc_train(runner, profile, root, index, parent_id, artifacts, receipts, history, state, public, *,
              stage_id=None, judge=None, compare_parent=False):
    key, task = profile["profile"], profile["task"]
    primary = "macro_f1" if key == "A" else "rmse"
    work = root / "work"
    work.mkdir()
    data_root = Path("/data") if runner.sandbox else public
    start = {
        "protocol": "contest.harness.workspace.v2", "run_id": f"offline-{key}",
        "prompt_version": "industrial-workspace-flexible-v3", "prompt": "按当前公开投影验证续训候选。",
        "dataset_key": key, "model_name": MODEL_NAME, "round_index": index, "stage_id": stage_id or f"{key}-{index}",
        "max_output_tokens": 256, "wall_seconds": 100, "rounds_per_dataset": 10,
        "task_contract": {"task": task, "metric": primary,
                          "metric_direction": "higher" if key == "A" else "lower",
                          "public_projection": {"train_path": str(data_root / "train.jsonl"),
                                                "validation_path": str(data_root / "validation.jsonl")}},
        "resource_limits": {"state_upload_bytes_per_round": 64 * 1024 * 1024},
        "parent_artifact": receipts[parent_id], "artifacts": list(receipts.values()),
        "parent_checkpoint_sha256": sha((artifacts[parent_id] / "checkpoint.npz").read_bytes()),
        "state_path": ("/state" if runner.sandbox else str(state)) if state else None,
        "state_sha256": sha(b"saved-native-state") if state else "",
    }
    if judge is not None and compare_parent:
        start["current_validation"] = {
            "artifact_id": parent_id, "stage_id": start["stage_id"], "round_index": index,
            "metrics": evaluate(runner, artifacts[parent_id], judge, profile),
        }
    wire, env = runner.command("train", work=work, public=public, parent=artifacts[parent_id], state=state)
    seen, calls, submitted, tokens = 0, [], [], 0
    record = None
    reply_state = state
    with tempfile.TemporaryFile(mode="w+t") as log:
        with subprocess.Popen(wire, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=log, text=True, encoding="utf-8") as child:
            timer = Timer(105, child.kill)
            timer.start()
            try:
                def reply(data):
                    child.stdin.write(json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n")
                    child.stdin.flush()

                reply(start)
                for line in child.stdout:
                    frame = json.loads(line)
                    kind = frame["type"]
                    if kind == "round_failed":
                        raise RuntimeError(f"SDK round failed: {frame.get('error')}")
                    if kind == "round_complete":
                        record = frame["record"]
                        assert record["selected_artifact_id"] in artifacts
                        assert record["model_call_ids"] == calls and calls
                        assert record["history_ids"] == [item["id"] for item in history]
                        assert all(record.get(f) for f in ("hypothesis", "reason", "change_summary"))
                        reply({"type": "round_ack", "accepted": True})
                        child.stdin.close()
                        break
                    assert frame["id"] == seen
                    seen += 1
                    if kind == "history_request":
                        response = {"type": "history_response", "records": history}
                    elif kind == "model_request":
                        assert start["prompt"] not in frame["messages"][0]["content"]
                        assert 1 <= frame["max_tokens"] <= start["max_output_tokens"]
                        call = f"local-{key}-{index}-{len(calls) + 1}"
                        calls.append(call)
                        arm = {"A": "adam", "B": "ridge", "C": "asymmetric"}[key]
                        suggestion = {"arm": arm, "e": 4, "lr": .004, "epochs": 4,
                                      "learning_rate": .004, "why": "合成漂移回归测试"}
                        content = json.dumps(suggestion)
                        token_input = (len(json.dumps(frame["messages"], ensure_ascii=False).encode()) + 3) // 4
                        token_output = (len(content.encode()) + 3) // 4
                        tokens += token_input + token_output
                        response = {"type": "model_response", "call_id": call,
                                    "response": {
                                        "choices": [{"message": {"content": content}}],
                                        "usage": {"prompt_tokens": token_input, "completion_tokens": token_output,
                                                  "total_tokens": token_input + token_output}}}
                    elif kind == "state_request":
                        assert frame["parent_state_sha256"] == start["state_sha256"]
                        reply_state = root / "state"
                        upload(frame["files"], reply_state)
                        response = {"type": "state_response", "state_sha256": sha(b"saved-native-state")}
                    elif kind == "artifact_read_request":
                        source = artifacts[frame["artifact_id"]] / frame["path"]
                        raw = source.read_bytes()
                        offset, length = frame["offset"], frame["length"]
                        chunk = raw[offset:offset + length]
                        response = {"type": "artifact_read_response", "eof": offset + len(chunk) == len(raw),
                                    "data_base64": base64.b64encode(chunk).decode()}
                    elif kind == "candidate_request":
                        assert frame["parent_artifact_id"] == parent_id
                        assert frame["parent_checkpoint_sha256"] == start["parent_checkpoint_sha256"]
                        assert frame["artifact"]["predict_argv"] == ["python3", "/app/harness.py", "predict"]
                        identifier = f"{key}-{index}-candidate-{len(submitted) + 1}"
                        target = root / identifier
                        upload(frame["files"], target)
                        target.chmod(0o755)
                        artifacts[identifier] = target
                        receipts[identifier] = descriptor(identifier, target)
                        scores = evaluate(runner, target, judge or public / "validation.jsonl", profile)
                        # These are the host stand-in's actual metrics, measured through the
                        # declared prediction entry. Old receipts intentionally remain unscoped.
                        receipts[identifier]["summary"] = {"metrics": scores, "stage_id": start["stage_id"],
                                                          "round_index": index}
                        response = {"type": "candidate_response", "artifact_id": identifier,
                                    "summary": {"metrics": scores}}
                        submitted.append(identifier)
                    else:
                        raise RuntimeError(f"unexpected SDK frame {kind}")
                    reply({"id": frame["id"], **response})
                if child.wait(timeout=10) or record is None:
                    raise RuntimeError("no accepted round_complete")
            except Exception as exc:
                if child.poll() is None:
                    child.kill()
                log.seek(0)
                raise RuntimeError(f"{key} round {index}: {exc}\n{log.read()[-2400:]}") from exc
            finally:
                timer.cancel()
    record.update(id=f"record-{key}-{index}", round_index=index,
                  summary=receipts[record["selected_artifact_id"]].get("summary", {}),
                  simulated_settled_tokens=tokens)
    return record, reply_state


def evaluate(runner, artifact, data, profile):
    # Use the same metric definitions as the official baseline and process
    # prediction through the SDK, including its JSONL output validation.
    from baselines.data import read_dataset
    from stage_gate import StageGate

    expected = read_dataset(data, profile["task"], profile["classes"])
    gate = StageGate.__new__(StageGate)
    gate.profile, gate.y, gate.classes, gate.cohorts = (
        profile["profile"], expected["y"], len(profile["classes"]), {})
    return gate.score(runner.predict(artifact, data, profile)).metrics


def run_task(runner, key, temp, rounds, official_base=None):
    from baselines.train import train_run

    profile = load_profile(key, runner.source)
    directory = temp / key
    directory.mkdir()
    initial = directory / "initial"
    if official_base:
        package = official_base / OP_NAMES[key]
        public = package / "public"
        initial.mkdir()
        shutil.copyfile(package / "checkpoint.npz", initial / "checkpoint.npz")
    else:
        baseline_data = directory / "stage-0"
        generate(baseline_data, profile, 0)
        train_run(key, baseline_data / "train.jsonl", baseline_data / "validation.jsonl", initial,
                  epochs=12 if key == "A" else (8 if key == "B" else 10))
    for file in initial.iterdir():
        file.chmod(0o644)
    baseline_id = f"baseline-{key}"
    artifacts = {baseline_id: initial}
    receipts = {baseline_id: descriptor(baseline_id, initial)}
    parent_id = baseline_id
    history, comparisons = [], []
    state = None
    primary = "macro_f1" if key == "A" else "rmse"
    started = time.monotonic()
    for index in range(1, rounds + 1):
        stage = (1, 1, 1, 1, 2, 2, 2, 3, 3, 3)[(index - 1) % 10]
        if not official_base:
            public = directory / f"stage-{stage}"
            if not public.exists():
                generate(public, profile, stage)
        round_dir = directory / f"round-{index}"
        round_dir.mkdir()
        record, state = rpc_train(runner, profile, round_dir, index, parent_id, artifacts, receipts,
                                  history, state, public)
        history.append(record)
        parent_id = record["selected_artifact_id"]
        if official_base:
            scoring_data = public / "validation.jsonl"
        else:
            shadow = directory / f"test-{stage}"
            if not shadow.exists():
                generate(shadow, profile, stage, held_out=True)
            scoring_data = shadow / "test.jsonl"
        baseline = evaluate(runner, initial, scoring_data, profile)
        deployed = evaluate(runner, artifacts[parent_id], scoring_data, profile)
        gain = ((deployed[primary] - baseline[primary]) if key == "A"
                else (baseline[primary] - deployed[primary])) / max(1e-9, baseline[primary])
        comparisons.append({"round": index, "stage": stage, "baseline": baseline, "deployed": deployed,
                            "primary_relative_gain": gain})
    counts = Counter(record["configuration"].get("selected_source", "unknown") for record in history)
    status = Counter(record["configuration"].get("experiment_status", "unknown") for record in history)
    return {"dataset_key": key, "primary": primary, "rounds": rounds, "selection_counts": dict(counts),
            "experiment_status_counts": dict(status), "mean_relative_gain": sum(x["primary_relative_gain"] for x in comparisons) / rounds,
            "worst_relative_gain": min(x["primary_relative_gain"] for x in comparisons),
            "wall_seconds_test_including_all_predictions": round(time.monotonic() - started, 3),
            "comparisons": comparisons, "records": history}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=10, choices=range(1, 11))
    parser.add_argument("--tasks", default="ABC")
    parser.add_argument("--base", type=Path, help="contest baseline packages with public projections")
    parser.add_argument("--output", type=Path, help="optional JSON report, including exportable experiment records")
    parser.add_argument("--image", help="run the submitted Docker image")
    parser.add_argument("--rootfs", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--submission-dir", type=Path, default=ROOT / "submission", help=argparse.SUPPRESS)
    parser.add_argument("--round-child", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.round_child:
        from contest_harness.cli import fail, load_submission
        from contest_harness.protocol import isolate_stdio
        from contest_harness.round import Round

        reader, writer = isolate_stdio()
        try:
            rnd = Round.start(reader, writer)
            rnd.parent.root = args.round_child
            load_submission().train(rnd)
            assert rnd._finished
            return 0
        except Exception as exc:
            fail(exc, writer)
            return 1
    if not args.tasks or any(key not in "ABC" for key in args.tasks) or len(set(args.tasks)) != len(args.tasks):
        parser.error("--tasks must contain distinct task letters A, B or C")
    os.environ["OPENBLAS_NUM_THREADS"] = os.environ["BASELINE_CPU_THREADS"] = "1"
    sys.path.insert(0, str(ROOT / "submission"))
    runner = HarnessProcess(args.submission_dir.resolve(), args.image, args.rootfs)
    print(json.dumps(runner.describe()), flush=True)
    with tempfile.TemporaryDirectory(prefix="zhixun-sdk-smoke-") as temporary:
        reports = [run_task(runner, key, Path(temporary).resolve(), args.rounds,
                            args.base.resolve() if args.base else None) for key in args.tasks]
    for report in reports:
        print(f"{report['dataset_key']}: {report['rounds']} rounds accepted, "
              f"mean/worst proxy gain = {report['mean_relative_gain']:.2%}/{report['worst_relative_gain']:.2%}, "
              f"selected {report['selection_counts']}, stages {report['experiment_status_counts']}")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({
            "data": "authorized_public_validation" if args.base else "synthetic_drift",
            "driver": MODEL_NAME, "official_score": None, "tasks": reports,
        }, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
