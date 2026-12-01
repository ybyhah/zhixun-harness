#!/usr/bin/env python3
"""Export actual per-round industrial training records as offline SwanLab runs."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path


def records(value):
    if isinstance(value, list):
        for item in value:
            yield from records(item)
    elif isinstance(value, dict):
        if isinstance(value.get("configuration"), dict):
            yield value
        else:
            for key in ("record", "records", "tasks"):
                if key in value:
                    yield from records(value[key])
            if isinstance(value.get("rounds"), dict):
                for group in value["rounds"].values():
                    yield from records(group)


def read(path):
    raw = path.read_text(encoding="utf-8-sig")
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        value = [json.loads(line) for line in raw.splitlines() if line.strip()]
    origin = value.get("data") if isinstance(value, dict) else None
    return list(records(value)), origin or "platform_or_local_round_records"


def add_numbers(payload, prefix, raw):
    if isinstance(raw, dict):
        for key, value in raw.items():
            if type(value) in (int, float) and math.isfinite(value):
                payload[f"{prefix}/{key}"] = value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="structured JSON or JSONL round records")
    parser.add_argument("--project", default="zhixun-harness")
    parser.add_argument("--log-dir", default="outputs/swanlog", type=Path)
    args = parser.parse_args()
    found, origin = read(args.report)
    grouped = defaultdict(list)
    for record in found:
        config = record["configuration"]
        if config.get("dataset_key") in {"A", "B", "C"} and type(config.get("round_index")) is int:
            grouped[config["dataset_key"]].append(record)
    if not grouped:
        parser.error("no stage-paired Harness round records found")
    import swanlab

    for dataset, runs in sorted(grouped.items()):
        ordered = sorted(runs, key=lambda item: item["configuration"]["round_index"])
        log = []
        for record in ordered:
            config = record["configuration"]
            log.append({
                "round": config["round_index"], "stage_id": config.get("stage_id"),
                "hypothesis": record.get("hypothesis"), "change": record.get("change_summary"),
                "decision": config.get("selected_source"), "reason": record.get("reason"),
                "gate_result": config.get("gate_result"), "drift": config.get("platform_drift"),
                "arm": config.get("arm"), "epochs": config.get("epochs"),
                "requested_epochs": config.get("requested_epochs"), "learning_rate": config.get("learning_rate"),
                "candidate_count": config.get("report_evidence", {}).get("candidate_count"),
            })
        run = swanlab.init(project=args.project, name=f"{dataset} {origin}", public=True, mode="offline",
                           log_dir=str(args.log_dir), config={"dataset": dataset, "data_origin": origin,
                                                           "round_audit": log})
        step = 0
        try:
            for record in ordered:
                cfg = record["configuration"]
                row = {"round": cfg["round_index"]}
                add_numbers(row, "timing", {k: cfg.get(k) for k in ("local_cpu_seconds", "local_wall_seconds")})
                for source, prefix in (("current_parent_public_metrics", "public_parent"),
                                       ("baseline_public_metrics", "public_baseline"),
                                       ("selected_public_metrics", "public_selected"),
                                       ("platform_metrics", "platform_candidate"),
                                       ("selected_platform_metrics", "platform_selected")):
                    add_numbers(row, prefix, cfg.get(source, {}))
                run.log(row, step=step)
                step += 1
                for attempt_index, attempt in enumerate(cfg.get("attempts", []), 1):
                    for evaluation in attempt.get("evaluations", []):
                        event = {"round": cfg["round_index"], "training/attempt": attempt_index}
                        add_numbers(event, "training", {key: evaluation.get(key)
                                                        for key in ("train_loss", "epoch", "steps", "strength")})
                        add_numbers(event, "retention", {
                            "public_anchor_points": evaluation.get("historical_retention_proxy")})
                        add_numbers(event, "trial_validation", evaluation.get("validation", {}))
                        add_numbers(event, "trial_cohort", evaluation.get("cohorts", {}))
                        run.log(event, step=step)
                        step += 1
        finally:
            run.finish()
    print(f"{len(grouped)} offline SwanLab runs written to {args.log_dir} ({origin})")


if __name__ == "__main__":
    main()
