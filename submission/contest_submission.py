"""Industrial training entry point for contest.harness.workspace.v2."""
from collections import Counter
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time

from baselines.model import Model, checkpoint_digest
import numpy as np

from adaptive import menus, recipes, search, stage_data
import rehearsal
from stage_gate import StageGate, metric_name, number, platform_check, stage_parent_metrics, summary_metrics

TASKS = ("classification", "regression")
PREDICT_ARGV = ["python3", "/app/harness.py", "predict"]
CHECKPOINT = "checkpoint.npz"
ROUND_CONFIG_LIMIT = 65536
PROMOTION_RESULTS = {"paired_public", "same_stage_platform", "robust_unpaired_projection",
                     "robust_public_disagreement"}
POLICY_VERSION = "drift-specialists-7.0"


def _short(text, limit=180):
    return str(text).encode("utf-8")[:limit].decode("utf-8", "ignore").strip()


def _call_model(rnd, history, gate, parent_score, eligible_menus):
    from contest_harness.errors import HarnessError

    # History is context for experiment design. Never treat its scores as a
    # current-stage baseline or include raw sample/label data in the request.
    recent = []
    for item in history[-2:]:
        config = item.get("configuration") or {}
        recent.append([item.get("round_index"), config.get("arm"),
                       config.get("epochs"), config.get("learning_rate"),
                       config.get("selected_source"), config.get("gate_result")])
    observed = None if gate is None else [
        round(gate.shift, 3), round(gate.out_of_range, 3),
        round(parent_score.metrics[gate.metric], 5),
    ]
    profile, index = rnd.dataset_key, rnd.round_index
    default = (eligible_menus[0], 3 if profile == "A" else 2, .003 if profile != "C" else .002)
    data = json.dumps([profile, index, observed, recent], ensure_ascii=False, separators=(",", ":"))
    user = (f"按公开投影选择续训策略。{data}\n"
            f"观测=[特征偏移,超范围率,父指标]，arm可选{'/'.join(eligible_menus)}。"
            '仅输出{"arm":"…"}')
    # The SDK requires a real call ID every round, including skips. Retry only
    # once after a rejected RPC, and let the SDK report a failed round if the
    # host cannot return any real call ID.
    options = dict(max_tokens=min(48, rnd.max_output_tokens), temperature=0, enable_thinking=False,
                   response_format={"type": "json_object"})
    try:
        receipt = rnd.model([{"role": "user", "content": user}], **options)
    except HarnessError as exc:
        if exc.code not in {"MODEL_RECEIPT_INVALID", "RPC_MISMATCH"}:
            raise
        receipt = rnd.model([{"role": "user", "content": user}],
                            max_tokens=min(48, rnd.max_output_tokens), temperature=0)

    arm, epochs, lr = default
    hypothesis = "按本轮分布和历史反馈试验保守续训配置"
    try:
        raw = receipt.text
        if raw.find("{") < 0 or raw.rfind("}") < raw.find("{"):
            raise ValueError("JSON reply required")
        suggestion = json.loads(raw[raw.find("{"):raw.rfind("}") + 1])
        selected = suggestion.get("arm")
        if selected in eligible_menus:
            arm = selected
        count = suggestion.get("e", suggestion.get("epochs"))
        if type(count) is int:
            epochs = count
        rate = suggestion.get("lr", suggestion.get("learning_rate"))
        if number(rate) and rate > 0:
            lr = float(rate)
        why = suggestion.get("why", suggestion.get("hypothesis"))
        if isinstance(why, str) and why.strip():
            hypothesis = _short(why) or hypothesis
    except (ValueError, AttributeError, TypeError):
        raw = receipt.text if isinstance(receipt.text, str) else ""
        scalar = raw.strip(" \r\n\t`'\"").lower()
        parsed_arm = re.search(r'["\']?arm["\']?\s*[:=]\s*["\']?([a-z_]+)', raw.lower())
        selected = parsed_arm.group(1) if parsed_arm else scalar
        if selected in eligible_menus:
            arm = selected
            hypothesis = f"平台建议 {arm}，在本轮同批公开投影上比较"
        else:
            hypothesis = "使用公开投影与历史记录确定候选训练策略"
    return arm, epochs, lr, hypothesis, receipt


def _eligible_skip(history, parent_id, train_sha, val_sha, previous_measured, unhealthy):
    if previous_measured < 3 or unhealthy or len(history) < 2:
        return False
    for item in history[-2:]:
        cfg = item.get("configuration") or {}
        if (cfg.get("policy_version") != POLICY_VERSION
                or cfg.get("parent_artifact_id") != parent_id
                or item.get("selected_artifact_id") != parent_id
                or cfg.get("train_sha256") != train_sha
                or cfg.get("validation_sha256") != val_sha
                or cfg.get("experiment_status") not in ("local_trials", "candidate_measured")
                or cfg.get("platform_drift", {}).get("status") == "HARMFUL"):
            return False
    return True


def _previous_count(history, field):
    return sum((item.get("configuration") or {}).get(field) is True for item in history)


def _measured_options(history, parent_id, train_sha, validation_sha):
    options = set()
    for record in history[-5:]:
        config = record.get("configuration") or {}
        if (not config.get("measured_experiment") or config.get("policy_version") != POLICY_VERSION
                or config.get("parent_artifact_id") != parent_id
                or config.get("train_sha256") != train_sha
                or config.get("validation_sha256") != validation_sha):
            continue
        for measurement in config.get("candidate_measurements", ()):
            option = measurement.get("trial") if isinstance(measurement, dict) else None
            if (isinstance(option, list) and len(option) == 7 and isinstance(option[0], str)
                    and all(number(value) for value in option[1:])):
                options.add(tuple(option))
    return options


def _reference(rnd, validation, parent, parent_score, gate):
    """Load the initial platform baseline saved once as native runtime state."""
    if rnd.round_index == 1:
        return rnd.parent.artifact_id, parent_score, parent
    if not rnd.state_path:
        return None, None, None
    state = Path(rnd.state_path)
    try:
        descriptor = state / "reference.json"
        checkpoint = state / "reference.npz"
        if (not descriptor.is_file() or descriptor.is_symlink()
                or descriptor.stat().st_size > 4096 or checkpoint.is_symlink()):
            return None, None, None
        stored = json.loads(descriptor.read_bytes())
        if (stored["run_id"] != rnd.frame.get("run_id")
                or stored["dataset_key"] != rnd.dataset_key
                or checkpoint_digest(checkpoint) != stored["checkpoint_sha256"]):
            return None, None, None
        original = Model.load(checkpoint)
        if any(original.meta.get(k) != parent.meta.get(k)
               for k in ("task", "profile", "classes", "paths", "target_unit")):
            return None, None, None
        return stored["artifact_id"], gate.score(original.predict(validation["x"])), original
    except (OSError, ValueError, KeyError, TypeError):
        return None, None, None


def _save_native_state(rnd, parent_path, sandbox, windows):
    from contest_harness.errors import HarnessError

    try:
        state = sandbox / "state"
        state.mkdir(mode=0o700)
        reference = state / "reference.npz"
        run_id = rnd.frame.get("run_id")
        if rnd.round_index == 1:
            shutil.copyfile(parent_path, reference)
            descriptor = {"run_id": run_id, "dataset_key": rnd.dataset_key, "artifact_id": rnd.parent.artifact_id,
                          "checkpoint_sha256": checkpoint_digest(reference)}
            (state / "reference.json").write_text(json.dumps(descriptor), encoding="utf-8")
        elif rnd.state_path:
            previous = Path(rnd.state_path)
            for name in ("reference.npz", "reference.json"):
                source = previous / name
                if source.is_file() and not source.is_symlink() and source.stat().st_size <= 16 * 1024 * 1024:
                    shutil.copyfile(source, state / name)
        rehearsal.save(state / "rehearsal.npz", windows, run_id, rnd.dataset_key)
        limit = rnd.limits.get("state_upload_bytes_per_round")
        if type(limit) is int and sum(item.stat().st_size for item in state.iterdir()) > limit:
            return False
        rnd.save_state(state)
        return True
    except (OSError, ValueError, HarnessError) as exc:
        print(f"native state unavailable: {type(exc).__name__}", file=sys.stderr)
        return False


def _recheck_history(rnd, history, sandbox, parent, train, validation, old_windows,
                     gate, incumbent, reference, excluded, *, deadline, unhealthy):
    from contest_harness.errors import HarnessError

    allowed = {row["artifact_id"]: row for row in rnd.artifacts
               if isinstance(row, dict) and isinstance(row.get("artifact_id"), str)}
    centers = np.median(train["x"], axis=0)
    median_y = float(np.median(train["y"]))
    similarity = {}
    for window in old_windows:
        earlier = np.median(window.x_train, axis=0)
        moved = np.abs(centers - earlier) / np.maximum(parent.scale, 1e-9)
        distance = float(np.quantile(moved, .85))
        if gate.profile != "A":
            distance += .7 * abs(median_y - float(np.median(window.y_train))) / parent.meta["target_scale"]
        previous = similarity.get(window.artifact_id, float("inf"))
        similarity[window.artifact_id] = min(previous, distance)
    ranked = sorted(reversed(history), key=lambda record:
                    similarity.get(record.get("selected_artifact_id"), float("inf")))
    checked = 0
    for record in ranked:
        if checked >= (2 if unhealthy else 1) or time.monotonic() + 3 >= deadline:
            break
        if not isinstance(record, dict):
            continue
        artifact = record.get("selected_artifact_id")
        if artifact in excluded or artifact not in allowed:
            continue
        source = record.get("configuration") or {}
        if source.get("selected_source") != "candidate":
            continue
        manifest = allowed[artifact].get("artifact") or {}
        if manifest.get("predict_argv") != PREDICT_ARGV or manifest.get("checkpoint_paths") != [CHECKPOINT]:
            continue
        files = allowed[artifact].get("files") or []
        if not files or any(not isinstance(f, dict) or type(f.get("size_bytes")) is not int for f in files):
            continue
        if sum(f["size_bytes"] for f in files) > 2 * 1024 * 1024:
            continue
        checked += 1
        excluded.add(artifact)
        try:
            restored = rnd.restore_artifact(artifact, sandbox / f"restored-{checked}")
            model = Model.load(restored / CHECKPOINT)
            if any(model.meta.get(k) != parent.meta.get(k)
                   for k in ("task", "profile", "classes", "paths", "target_unit")):
                continue
            score = gate.score(model.predict(validation["x"]))
            if (gate.check(score, incumbent, improve=True) == "passed"
                    and (reference is None or gate.check(score, reference, improve=False) == "passed")):
                return artifact, record["id"], score, model
        except (OSError, ValueError, KeyError, HarnessError) as exc:
            print(f"historical artifact recheck failed: {type(exc).__name__}", file=sys.stderr)
    return None


def _write_candidate(directory, candidate, config, parent, attempts):
    directory.mkdir(mode=0o700)
    path = directory / CHECKPOINT
    candidate.model.save(path)
    report = {
        "format": "contest.cpu-adaptation-report.v2",
        "profile": config["dataset_key"], "round_index": config["round_index"],
        "seed": candidate.model.meta["seed"], "configuration": config,
        "parent_checkpoint_sha256": config["parent_checkpoint_sha256"],
        "checkpoint_sha256": checkpoint_digest(path),
        "initial_steps": parent.meta["steps"], "final_steps": candidate.model.meta["steps"],
        "validation_before": config["current_parent_public_metrics"],
        "validation_after": candidate.score.metrics, "experiments": attempts,
    }
    (directory / "training.json").write_text(
        json.dumps(report, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def _archived_specialist(rnd, history, sandbox, parent):
    """Recover a previously accepted local correction after a global refit."""
    from contest_harness.errors import HarnessError

    if any(head.config["kind"] == "spectral_ridge" for head in parent.scopes):
        return ()
    available = {entry.get("artifact_id"): entry for entry in rnd.artifacts if isinstance(entry, dict)}
    for item in reversed(history):
        config = item.get("configuration") or {}
        arm = config.get("arm") or ""
        if (config.get("selected_source") != "candidate" or not isinstance(arm, str)
                or not arm.startswith(("drift_spectral_", "drift_active_"))):
            continue
        identity = item.get("selected_artifact_id")
        entry = available.get(identity, {})
        files = entry.get("files") or []
        if (not files or any(not isinstance(f, dict) or type(f.get("size_bytes")) is not int for f in files)
                or sum(f["size_bytes"] for f in files) > 2 * 1024 * 1024):
            continue
        try:
            saved = rnd.restore_artifact(identity, sandbox / "historical-specialist")
            model = Model.load(saved / CHECKPOINT)
            if any(model.meta.get(k) != parent.meta.get(k) for k in ("profile", "paths", "task", "target_unit")):
                return ()
            return tuple(head for head in model.scopes
                         if head.config["kind"] == "spectral_ridge" and "route_coef" in head.tensors)
        except (OSError, ValueError, HarnessError) as exc:
            print(f"historical specialist unavailable: {type(exc).__name__}", file=sys.stderr)
            return ()
    return ()


def _fit_round_config(config):
    raw = json.dumps(config, allow_nan=False, separators=(",", ":")).encode()
    if len(raw) <= ROUND_CONFIG_LIMIT:
        return
    compact = []
    for attempt in config["attempts"]:
        trials = attempt["evaluations"]
        representative = next((trial for trial in trials if trial.get("gate") == "passed"), None)
        if representative is None and trials:
            representative = trials[0]
        compact.append({
            **{key: value for key, value in attempt.items() if key != "evaluations"},
            "evaluation_count": len(trials),
            "evaluations": [representative] if representative is not None else [],
        })
    config["attempts"] = compact
    config["attempt_details_compacted"] = True


def _finish(rnd, history, receipt, hypothesis, config, selected, change, reason,
            attempts, submitted, started, processor_time, seed):
    call_ids = list(rnd.call_ids)
    history_ids = [item["id"] for item in history]
    measured = bool(submitted)
    complete = bool(attempts and any(attempt["evaluations"] for attempt in attempts))
    gate_counts = Counter(event.get("gate", "unavailable").split(":")[0]
                          for attempt in attempts for event in attempt["evaluations"])
    config.update({
        "current_model_call_id": receipt.call_id,
        "measured_experiment": measured,
        "complete_experiment": complete,
        "measured_loops_total": _previous_count(history, "measured_experiment") + int(measured),
        "complete_loops_total": _previous_count(history, "complete_experiment") + int(complete),
        "local_wall_seconds": round(time.monotonic() - started, 4),
        "local_cpu_seconds": round(time.process_time() - processor_time, 4),
        "attempts": attempts,
        "local_gate_counts": dict(gate_counts),
        "loop_evidence": {
            "history_read": True, "history_ids": history_ids, "model_call_ids": call_ids,
            "hypothesis_recorded": True, "experiment_status": config["experiment_status"],
            "decision_source": config["decision_source"], "complete": complete,
        },
        "report_evidence": {
            "hypothesis": hypothesis, "change_summary": change, "reason": reason,
            "history_ids": history_ids, "model_call_ids": call_ids,
            "candidate_count": len(submitted), "candidate_artifact_ids": submitted,
            "selected_artifact_id": selected,
        },
    })
    response = getattr(receipt, "response", {})
    usage = response.get("usage", {}) if isinstance(response, dict) else {}
    if isinstance(usage, dict):
        config["model_usage"] = {key: usage[key] for key in ("prompt_tokens", "completion_tokens", "total_tokens")
                                 if type(usage.get(key)) is int and usage[key] >= 0}
    _fit_round_config(config)
    rnd.finish(selected_artifact_id=selected, hypothesis=hypothesis,
               change_summary=change, reason=reason, configuration=config, seed=seed,
               history_ids=history_ids, model_call_ids=call_ids)


def _parent_path(rnd):
    declared = rnd.parent.descriptor["checkpoint_paths"]
    name = CHECKPOINT if CHECKPOINT in declared else next(
        (path for path in declared if path.endswith(".npz")), CHECKPOINT)
    path = rnd.parent.path(name)
    # ParentView checks against the file manifest. Match the round's explicit
    # continuation digest as well.
    digest = rnd.parent.checkpoint_sha256
    if checkpoint_digest(path) != (digest if digest.startswith("sha256:") else "sha256:" + digest):
        raise ValueError("checkpoint does not match the round parent digest")
    return path


def train(rnd):
    from contest_harness.errors import HarnessError

    started, processor_time = time.monotonic(), time.process_time()
    wall = rnd.wall_seconds if number(rnd.wall_seconds) and rnd.wall_seconds > 0 else 60
    # Leave time for the platform's own inference/validation and completion RPC.
    hard_local_deadline = started + max(1, wall - min(25, max(5, wall / 3)))
    history = rnd.history()
    profile = rnd.dataset_key
    task = rnd.task["task"]
    main_metric = metric_name(rnd.task.get("metric", "macro_f1" if task == "classification" else "rmse"))
    direction = rnd.task.get("metric_direction", "higher" if task == "classification" else "lower")
    parent_id = rnd.parent.artifact_id
    config = {
        "policy_version": POLICY_VERSION, "dataset_key": profile,
        "round_index": rnd.round_index, "stage_id": rnd.stage_id,
        "parent_artifact_id": parent_id, "parent_checkpoint_sha256": rnd.parent.checkpoint_sha256,
        "epochs": 0, "learning_rate": None, "arm": None, "selected_source": "parent",
        "platform_metrics": {}, "selected_platform_metrics": {},
        "decision_source": "paired_public", "experiment_status": "not_started",
    }
    gate = parent_score = None
    prepare_error = None
    seed = 42
    try:
        parent_path = _parent_path(rnd)
        parent = Model.load(parent_path)
        if (parent.meta["task"] != task or parent.meta.get("profile") != profile
                or task != ("classification" if profile == "A" else "regression")):
            raise ValueError("task contract does not match the supplied checkpoint")
        if profile == "B" and parent.meta.get("target_unit") != rnd.task.get("target_unit", "minutes"):
            raise ValueError("bearing checkpoint and task target units differ")
        data_deadline = started + min(45, max(4, wall * .42))
        train_data, validation = stage_data(rnd, parent, min(hard_local_deadline, data_deadline))
        gate = StageGate(profile, main_metric, direction, train_data, validation, parent, objective=True)
        parent_score = gate.score(parent.predict(validation["x"]))
        if main_metric not in parent_score.metrics or direction not in ("higher", "lower"):
            raise ValueError("unsupported task metric contract")
        config["current_parent_public_metrics"] = parent_score.metrics
        config["parent_public_cohorts"] = parent_score.cohorts
        config["train_rows"], config["validation_rows"] = len(train_data["y"]), len(validation["y"])
        config["train_sha256"], config["validation_sha256"] = train_data["sha256"], validation["sha256"]
        seed = parent.meta["seed"]
    except (ValueError, TypeError, OSError, HarnessError) as exc:
        prepare_error = type(exc).__name__
        print(f"stage preparation failed: {prepare_error}", file=sys.stderr)

    drift = prepare_error is None and (gate.shift > .20 or gate.out_of_range > .015)
    menu = menus(profile, drift or (profile in ("B", "C") and rnd.round_index <= 2))
    arm, epochs, lr, hypothesis, receipt = _call_model(
        rnd, history, None if prepare_error else gate, parent_score, menu)
    if prepare_error:
        config.update(gate_result="prepare_failed", failure=prepare_error, decision_source="failure_fallback",
                      experiment_status="prepare_failed")
        return _finish(rnd, history, receipt, hypothesis, config, parent_id,
                       "本轮数据或父 checkpoint 校验失败", "保留平台父模型，继续下一轮",
                       [], [], started, processor_time, seed)

    allowed = {row.get("artifact_id") for row in rnd.artifacts if isinstance(row, dict)}
    ref_id, reference, reference_model = _reference(rnd, validation, parent, parent_score, gate)
    window_key = f"{rnd.stage_id}:{validation['sha256']}"
    windows = rehearsal.load(rnd.state_path, rnd.frame.get("run_id"), profile, len(parent.meta["paths"]))
    old_windows = rehearsal.past(windows, window_key, train_data["sha256"], validation["sha256"])
    historical_floor = rehearsal.retention_points(parent, old_windows, main_metric, direction)
    config["historical"] = {"used_windows": len(old_windows), "current_parent_retention_proxy": historical_floor}
    config["baseline_public_metrics"] = reference.metrics if reference else {}
    config["baseline_public_cohorts"] = reference.cohorts if reference else {}
    incumbent, selected, selected_model = parent_score, parent_id, parent
    unhealthy = reference is not None and gate.check(parent_score, reference, improve=False) != "passed"
    if unhealthy and ref_id in allowed and ref_id != parent_id:
        if gate.check(reference, parent_score, improve=True) == "passed":
            incumbent, selected, selected_model = reference, ref_id, reference_model
            config.update(selected_source="history", decision_source="history_recheck")
    config["platform_drift"] = {
        "detector": "paired_public_and_feature_shift",
        "status": "HARMFUL" if unhealthy else ("SHIFT" if drift else "STABLE"),
        "feature_shift": round(gate.shift, 4), "out_of_range": round(gate.out_of_range, 4),
        "parent_below_stage_floor": unhealthy,
    }
    config["selected_public_metrics"], config["selected_public_cohorts"] = incumbent.metrics, incumbent.cohorts
    parent_metrics = stage_parent_metrics(rnd, validation["sha256"])
    carried_metrics = {}
    if profile == "C" and old_windows and not parent_metrics:
        carried_metrics = stage_parent_metrics(rnd, validation["sha256"], history)
    config["parent_platform_metrics"] = parent_metrics or carried_metrics
    config["same_projection_parent_receipt"] = bool(carried_metrics)
    if selected == parent_id:
        config["selected_platform_metrics"] = config["parent_platform_metrics"]
    measured = _previous_count(history, "measured_experiment")
    if _eligible_skip(history, parent_id, train_data["sha256"], validation["sha256"],
                      measured, unhealthy):
        config.update(gate_result="unchanged_projection_after_plateau", experiment_status="training_skipped",
                      decision_source="resource_policy")
        return _finish(rnd, history, receipt, hypothesis, config, selected,
                       "公开投影与已验证轮次一致，本轮跳过重复训练",
                       "同一父模型近两次实验均未上线，保留当前模型", [], [], started, processor_time, seed)

    explore = rnd.round_index <= 3 or drift or unhealthy or config["selected_source"] == "history"
    if history and history[-1].get("selected_artifact_id") == parent_id:
        previous = history[-1].get("configuration") or {}
        explore |= (previous.get("selected_source") == "parent"
                    or previous.get("validation_sha256") != config["validation_sha256"])
    planned = recipes(profile, arm, epochs, lr, history, parent_id, train_data["sha256"], explore=explore)
    work = Path(os.environ.get("CONTEST_WORK", "/workspace"))
    attempts, submitted_ids = [], []
    change = "从平台父模型构建并验证候选"
    reason = "保留当前模型"
    try:
        with tempfile.TemporaryDirectory(prefix="zhixun-round-", dir=work) as tmp:
            sandbox = Path(tmp)
            if (unhealthy or drift) and history and time.monotonic() + 3 < hard_local_deadline:
                previous = history[-1].get("configuration") or {}
                if previous.get("validation_sha256") != config["validation_sha256"]:
                    recovered = _recheck_history(
                        rnd, history, sandbox, parent, train_data, validation, old_windows,
                        gate, incumbent, reference, {selected, parent_id, ref_id},
                        deadline=hard_local_deadline, unhealthy=unhealthy)
                    if recovered is not None:
                        restored_id, selected_history_id, restored_score, restored_model = recovered
                        retention = rehearsal.retention_points(restored_model, old_windows, main_metric, direction)
                        if retention >= historical_floor - .45:
                            selected, incumbent, selected_model = restored_id, restored_score, restored_model
                            config.update(selected_source="history", decision_source="history_recheck",
                                          selected_history_id=selected_history_id, selected_platform_metrics={},
                                          selected_public_metrics=incumbent.metrics,
                                          selected_public_cohorts=incumbent.cohorts)
            local_deadline = min(hard_local_deadline, time.monotonic() + (19 if profile == "C" else 14))
            measured_options = _measured_options(
                history, parent_id, train_data["sha256"], validation["sha256"])
            restored_specialists = ()
            if profile in ("B", "C") and len(old_windows) >= 3 and time.monotonic() + 8 < local_deadline:
                restored_specialists = _archived_specialist(rnd, history, sandbox, parent)
            candidates, probe, attempts = search(
                parent, train_data, validation, gate, incumbent, reference, planned,
                local_deadline, old_windows, measured_options, restored_specialists)
            config.update(experiment_status="local_trials" if attempts else "budget_exhausted",
                          gate_result="no_safe_gain" if attempts else "budget_exhausted")
            stage_measured = any(
                (record.get("configuration") or {}).get("validation_sha256") == validation["sha256"]
                and (record.get("configuration") or {}).get("measured_experiment") is True
                for record in history)
            probe_allowed = measured < 3 or (profile == "C" and not stage_measured)
            measurement_only = not candidates and probe is not None and probe_allowed
            if measurement_only:
                candidates = [probe]
            limit = rnd.limits.get("candidate_submissions_per_round")
            count = max(0, min(2, limit)) if type(limit) is int else 2
            config["candidate_measurements"] = []
            bound_parent = config["parent_platform_metrics"] if selected == parent_id else {}
            winner = None
            ordinary = [c for c in candidates if not c.recipe.experimental]
            challenger = next((c for c in candidates if c.recipe.experimental), None)
            for position in range(1, count + 1):
                if position > 1 and time.monotonic() + 10 >= hard_local_deadline:
                    break
                if position == 1:
                    candidate = ordinary[0] if ordinary else challenger
                elif winner is None:
                    candidate = ordinary[1] if len(ordinary) > 1 else (challenger if ordinary else None)
                elif (not winner[2].recipe.experimental
                      and (winner[5] == "same_stage_platform"
                           or (challenger is not None and challenger.recipe.arm.startswith("drift_")))):
                    candidate = challenger
                else:
                    candidate = None
                if candidate is None:
                    break
                recipe, strength = candidate.recipe, candidate.blend
                actual_epochs = candidate.model.meta["epochs"] - parent.meta["epochs"]
                details = dict(arm=recipe.arm, epochs=actual_epochs, learning_rate=recipe.lr,
                               requested_epochs=recipe.epochs, blend=strength,
                               candidate_trial=list(candidate.measurement),
                               candidate_historical_retention_proxy=candidate.retention,
                               candidate_public_metrics=candidate.score.metrics,
                               candidate_public_cohorts=candidate.score.cohorts,
                               guarded_drift_candidate=recipe.experimental,
                               measurement_only=measurement_only)
                config.update(details)
                change = f"父模型续训 {recipe.arm}，epochs={actual_epochs}，lr={recipe.lr:g}，强度={strength:g}"
                directory = sandbox / f"candidate-{position}"
                try:
                    _write_candidate(directory, candidate, config, parent, attempts)
                except ValueError as exc:
                    config["candidate_save_failure"] = type(exc).__name__
                    config["gate_result"] = "invalid_candidate_checkpoint"
                    reason = "候选检查点校验失败，保留有效模型"
                    continue
                try:
                    response = rnd.submit_candidate(
                        directory, hypothesis=hypothesis, change_summary=change,
                        configuration={**config, "model_call_id": receipt.call_id},
                        seed=seed, checkpoint_paths=[CHECKPOINT], code_paths=[], predict_argv=PREDICT_ARGV)
                except HarnessError as exc:
                    if position == 1:
                        raise
                    config["alternative_failure"] = exc.code
                    break
                submitted_ids.append(response["artifact_id"])
                metrics = summary_metrics(response)
                config["platform_metrics"] = metrics
                config["experiment_status"] = "candidate_measured"
                result = platform_check(gate, metrics, bound_parent, candidate.score, incumbent)
                if (carried_metrics and result == "same_stage_platform"
                        and candidate.retention + 1e-9 < historical_floor):
                    # Reusing a receipt can rescue a previously unmeasurable
                    # update. Require the complete historical score to hold
                    # when that receipt is the reason the candidate passes.
                    result = platform_check(gate, metrics, {}, candidate.score, incumbent)
                config["gate_result"] = result
                config["candidate_measurements"].append({
                    "artifact_id": response["artifact_id"], "trial": list(candidate.measurement),
                    "metrics": metrics, "gate_result": result,
                })
                probe_confirmed = (
                    measurement_only and result == "same_stage_platform"
                    and abs(metrics[main_metric] - bound_parent[main_metric]) >= (
                        .008 if profile == "A" else .024 * bound_parent[main_metric])
                    and gate.check(candidate.score, incumbent, improve=False) in ("passed", "main_metric_degraded")
                )
                if result not in PROMOTION_RESULTS or (measurement_only and not probe_confirmed):
                    reason = f"候选未上线（{result if not measurement_only else '仅测量'}），保留有效模型"
                    continue
                if winner is not None:
                    prior_metrics, prior_candidate = winner[1], winner[2]
                    difference = metrics[main_metric] - prior_metrics[main_metric]
                    improves_winner = difference > 1e-8 if direction == "higher" else difference < -1e-8
                    same_stage = result == "same_stage_platform" and winner[5] == "same_stage_platform"
                    protects_history = (recipe.arm == "drift_keep_specialist" and difference <= 1e-8
                                        and candidate.retention > prior_candidate.retention + .025
                                        and gate.gain(candidate.score, prior_candidate.score) >= -1e-8)
                    improves_winner |= protects_history
                    confirmed = same_stage or (recipe.arm.startswith("drift_") and
                                               gate.paired_support(candidate.score, prior_candidate.score, .027))
                    confirmed |= protects_history
                    if (not improves_winner or not confirmed or platform_check(
                            gate, metrics, prior_metrics, candidate.score,
                            prior_candidate.score) != "same_stage_platform"):
                        break
                winner = (response["artifact_id"], metrics, candidate, details, change, result)
            if winner is not None:
                selected, metrics, candidate, details, change, result = winner
                selected_model = candidate.model
                config.update(details, selected_source="candidate", decision_source=result,
                              gate_result=result, platform_metrics=metrics, selected_history_id=None,
                              selected_public_metrics=candidate.score.metrics,
                              selected_public_cohorts=candidate.score.cohorts,
                              selected_platform_metrics=metrics)
                reason = "候选通过本阶段同批比较及平台验证，采用本轮候选"
            if not candidates:
                if not attempts:
                    change = "本轮可用训练时间不足"
                else:
                    reason = "本轮候选未同时达到主指标和分群安全线，保留有效模型"
    except (OSError, ValueError, HarnessError, np.linalg.LinAlgError) as exc:
        config.update(experiment_status="train_failed", gate_result="train_failed",
                      failure=type(exc).__name__, decision_source="failure_fallback")
        print(f"training or candidate RPC failed: {type(exc).__name__}", file=sys.stderr)
        change = "候选训练或测量失败"
        reason = "保留本轮已校验的可用模型，继续下一轮"
    if config["selected_source"] == "history":
        reason += "。恢复当前公开投影上重新验证过的授权历史模型"
    config["historical"]["selected_retention_proxy"] = rehearsal.retention_points(
        selected_model, old_windows, main_metric, direction)
    if time.monotonic() + 3 < hard_local_deadline:
        try:
            edited = rehearsal.updated(windows, window_key, train_data, validation, selected, selected_model, main_metric)
            if edited is not windows:
                with tempfile.TemporaryDirectory(prefix="zhixun-state-", dir=work) as tmp:
                    config["historical"]["state_saved"] = _save_native_state(rnd, parent_path, Path(tmp), edited)
        except (OSError, ValueError) as exc:
            config["historical"]["state_saved"] = False
            print(f"stage snapshot unavailable: {type(exc).__name__}", file=sys.stderr)
    return _finish(rnd, history, receipt, hypothesis, config, selected, change, reason,
                   attempts, submitted_ids, started, processor_time, seed)


@lru_cache(maxsize=2)
def _prediction_model(path):
    return Model.load(path)


def predict(sample, model_dir):
    from baselines.data import flatten

    path = os.environ.get("CONTEST_ARTIFACT_PATH") or str(model_dir / CHECKPOINT)
    model = _prediction_model(path)
    paths, values = flatten(sample.inputs)
    if paths != model.meta["paths"] or sample.task != model.meta["task"]:
        raise ValueError("prediction schema differs from checkpoint")
    prediction = model.predict(np.asarray([values], dtype=np.float64))[0]
    if sample.task == "regression":
        return {"value": float(prediction)}
    # SDK requires a unique top score. Keep NumPy argmax semantics for ties.
    top = int(prediction.argmax())
    if np.count_nonzero(prediction == prediction[top]) > 1:
        prediction[top] = np.nextafter(prediction[top], 1.0)
    return [{"label": label, "score": float(score)}
            for label, score in zip(model.meta["classes"], prediction)]
