#!/usr/bin/env python3
"""Compute the five enterprise-stage awards from frozen-stage observations."""
import argparse
import json
import math
from pathlib import Path


def clip(value):
    return max(0.0, min(1.0, value))


def mean(values):
    return math.fsum(values) / len(values)


def nonnegative(value, field):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{field} must be finite and nonnegative")
    return float(value)


def main_metric(key, value):
    value = nonnegative(value, f"{key} metric")
    if key == "A" and value > 1:
        raise ValueError("A uses Macro F1 in [0, 1]")
    return value


def score_task(key, package):
    stages = package["stages"]
    if not stages:
        raise ValueError(f"{key} has no frozen stages")
    names, values, gains = [], [], []
    for stage in stages:
        name = stage["id"]
        if not isinstance(name, str) or not name or name in names:
            raise ValueError("frozen stages must have distinct nonempty IDs")
        names.append(name)
        base, reference, observed = (main_metric(key, stage[field])
                                     for field in ("baseline", "reference", "observed"))
        direction = 1 if key == "A" else -1
        denominator = direction * (reference - base)
        if denominator <= 0:
            raise ValueError(f"{key} stage {name}: reference must improve on baseline")
        values.append(observed)
        gains.append(direction * (observed - base) / denominator)

    events = package["drift_events"]
    starts = [names.index(point) for point in events]
    if starts != sorted(set(starts)) or starts and starts[0] < 1:
        raise ValueError(f"{key} drift starts must be ordered and have a preceding stage")
    recovery_details = []
    for start, stop in zip(starts, starts[1:] + [len(stages)]):
        before = values[start - 1]
        target = before * .90 if key == "A" else before / .90
        offset = next((i - start + 1 for i in range(start, stop)
                       if (values[i] >= target if key == "A" else values[i] <= target)), None)
        recovery_details.append({"starts_at": names[start], "pre_drift_value": before, "target": target,
                                 "recovery_stages": offset, "points": 5.0 / offset if offset else 0.0})

    retention = []
    for item in package["old_samples"]:
        selected, final = (main_metric(key, item[field]) for field in ("then_model", "final_model"))
        numerator, denominator = (final, selected) if key == "A" else (selected, final)
        rate = numerator / denominator if denominator else 1.0
        retention.append({"id": item["id"], "retention": rate, "points": 5 * clip(rate / .95)})
    if not retention:
        raise ValueError(f"{key} requires old-stage observations for retention")
    return {
        "stage_gains": dict(zip(names, gains, strict=True)),
        "unclipped_average_gain": mean(gains),
        "drift_stream_points": 15 * clip(mean(gains)),
        "worst_stage_points": 5 * clip(min(gains)),
        "recovery_events": recovery_details,
        "recovery_points": mean([x["points"] for x in recovery_details]) if starts else 5.0,
        "retention_samples": retention,
        "retention_points": mean([x["points"] for x in retention]),
    }


def score_resources(raw_gain, resource, peers):
    cpu, gpu, tokens, labels = (nonnegative(resource[k], k) for k in
                                ("cpu_core_seconds", "gpu_seconds", "settled_tokens", "released_labels"))
    cost = math.fsum((cpu / 3600, gpu / 3600, tokens / 1e6, labels / 1000))
    if cost <= 0:
        raise ValueError("the whole-run cost must be positive")
    gain = raw_gain if raw_gain > 1e-12 else 0.0
    efficiency = gain / cost
    lengths = []
    for team, runs in peers.items():
        if not isinstance(runs, list) or not runs:
            raise ValueError(f"missing peer runs for {team}")
        lengths.append(max(nonnegative(value, "peer efficiency") for value in runs))
    greater, tied = sum(n > efficiency for n in lengths), sum(n == efficiency for n in lengths)
    rank = 1 + greater + tied / 2
    if gain == 0:
        points = 0
    elif not lengths:
        points = 5
    else:
        # Rank has half-steps. Keep the floor operation exact on boundaries.
        points = max(1, 5 - (5 * (2 * greater + tied)) // (2 * len(lengths)))
    return {"reward": gain, "cost": cost, "efficiency": efficiency, "rank": rank,
            "teams": len(lengths) + 1, "points": points}


def score_report(document):
    by_task = document["packages"]
    if set(by_task) != {"A", "B", "C"}:
        raise ValueError("the score requires all three equally weighted packages")
    details = {key: score_task(key, by_task[key]) for key in ("A", "B", "C")}
    points = {name: mean([item[name] for item in details.values()]) for name in
              ("drift_stream_points", "worst_stage_points", "recovery_points", "retention_points")}
    subtotal = math.fsum(points.values())
    reward = mean([item["unclipped_average_gain"] for item in details.values()])
    resource = score_resources(reward, document["resources"], document["peer_efficiencies"])
    points["resource_points"] = resource["points"]
    return {"total": math.fsum(points.values()), "before_resource": subtotal, "points": points,
            "packages": details, "resource": resource,
            "minimum_if_positive_reward": subtotal + int(resource["reward"] > 0),
            "ceiling_with_resource_points": subtotal + (5 if resource["reward"] > 0 else 0)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="JSON with frozen stages, old-sample observations and whole-run cost")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = score_report(json.loads(args.input.read_text(encoding="utf-8")))
    result_json = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(result_json, encoding="utf-8")
    else:
        print(result_json, end="")


if __name__ == "__main__":
    main()
