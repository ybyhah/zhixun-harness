"""Read only explicitly supplied public training/validation data."""
import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path
import re
import time

import numpy as np

MAX_BYTES = 128 * 1024 * 1024
FORBIDDEN_INPUTS = {"truerul", "normalizedrul", "remainingusefullife", "rul", "totalsnapshots"}


def sha256(raw):
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def json_value(raw):
    def reject(_):
        raise ValueError("nonfinite JSON number")
    return json.loads(raw, object_pairs_hook=unique_object, parse_constant=reject)


@lru_cache(maxsize=4096)
def _allowed_key(key):
    return re.sub(r"[^a-z0-9]", "", key.lower()) not in FORBIDDEN_INPUTS


@lru_cache(maxsize=8192)
def _encode_path(path):
    return json.dumps(path, ensure_ascii=False, separators=(",", ":"))


@lru_cache(maxsize=256)
def _flat_paths(layout):
    paths = []
    for key, count in layout:
        prefix = (("key", key),)
        if count is None:
            paths.append(_encode_path(prefix))
        else:
            paths.extend(_encode_path((*prefix, ("index", i))) for i in range(count))
    return tuple(paths)


def _flat_dictionary(inputs):
    """Read the common sensor-vector layout without visiting each JSON path."""
    if type(inputs) is not dict or not inputs or any(type(key) is not str for key in inputs):
        return None
    layout, values = [], []
    for key, element in sorted(inputs.items()):
        if not _allowed_key(key):
            raise ValueError("target-derived input field is not allowed")
        if type(element) is list:
            layout.append((key, len(element)))
            for value in element:
                if type(value) not in (int, float) or not math.isfinite(value):
                    return None
                values.append(float(value))
        elif type(element) in (int, float) and math.isfinite(element):
            layout.append((key, None))
            values.append(float(element))
        else:
            return None
    if not 1 <= len(values) <= 4096:
        raise ValueError("expected 1..4096 numeric features")
    return list(_flat_paths(tuple(layout))), values


def flatten(inputs):
    flat = _flat_dictionary(inputs)
    if flat is not None:
        return flat
    paths, values = [], []
    def visit(value, path, depth):
        if depth > 16:
            raise ValueError("input nesting exceeds limit")
        if isinstance(value, dict):
            for key in sorted(value):
                if not isinstance(key, str) or not _allowed_key(key):
                    raise ValueError("target-derived input field is not allowed")
                visit(value[key], (*path, ("key", key)), depth + 1)
        elif isinstance(value, list):
            for index, child in enumerate(value):
                visit(child, (*path, ("index", index)), depth + 1)
        elif isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
            paths.append(_encode_path(path))
            values.append(float(value))
        else:
            raise ValueError("model inputs must contain finite numeric features only")
    visit(inputs, (), 0)
    if not values or len(values) > 4096:
        raise ValueError("expected 1..4096 numeric features")
    return paths, values


def read_dataset(path, task, classes=None, expected_paths=None, *, deadline=None):
    path = Path(path)
    if not path.is_file() or path.is_symlink() or path.stat().st_size > MAX_BYTES:
        raise ValueError("dataset must be a regular JSONL file no larger than 128 MiB")
    digest = hashlib.sha256()
    ids, blocks, features, targets = [], [], [], []
    seen = set()
    paths = expected_paths
    labels = {name: index for index, name in enumerate(classes or [])}
    if task not in ("classification", "regression"):
        raise ValueError("unsupported task")
    with path.open("rb") as stream:
        for number, line in enumerate(stream, 1):
            if deadline is not None and number % 256 == 1 and time.monotonic() >= deadline:
                raise TimeoutError("public projection read budget exhausted")
            digest.update(line)
            if not line.strip():
                continue
            row = json_value(line.decode("utf-8"))
            if not isinstance(row, dict) or not {"id", "inputs", "answer"} <= set(row):
                raise ValueError(f"line {number}: id, inputs and answer are required")
            identity = row["id"]
            if not isinstance(identity, str) or not identity or identity in seen:
                raise ValueError(f"line {number}: sample IDs must be nonempty and unique")
            current_paths, values = flatten(row["inputs"])
            if paths is None:
                paths = current_paths
            if current_paths != paths:
                raise ValueError(f"line {number}: feature schema changed")
            answer = row["answer"]
            if task == "classification":
                if not isinstance(answer, str) or answer not in labels:
                    raise ValueError(f"line {number}: label is outside the configured class list")
                target = labels[answer]
            else:
                if not isinstance(answer, (float, int)) or isinstance(answer, bool) or not math.isfinite(answer) or answer < 0:
                    raise ValueError(f"line {number}: RUL must be a finite nonnegative number")
                target = float(answer)
            ids.append(identity)
            seen.add(identity)
            features.append(values)
            targets.append(target)
            if len(features) == 1024:
                blocks.append(np.asarray(features, dtype=np.float64))
                features.clear()
    if not ids:
        raise ValueError("dataset is empty")
    if features:
        blocks.append(np.asarray(features, dtype=np.float64))
    return {"ids": ids, "x": blocks[0] if len(blocks) == 1 else np.concatenate(blocks),
            "y": np.asarray(targets, dtype=np.int64 if task == "classification" else np.float64),
            "paths": paths, "sha256": "sha256:" + digest.hexdigest()}
