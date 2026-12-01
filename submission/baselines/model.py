"""Small NumPy MLP + Adam. Checkpoints preserve every state needed to resume."""
import hashlib
import io
import json
import math
import os
from pathlib import Path
import time
import zipfile

_THREADS = int(os.environ.get("BASELINE_CPU_THREADS", "1"))
if not 1 <= _THREADS <= 8:
    raise ValueError("BASELINE_CPU_THREADS must be between 1 and 8")
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = str(_THREADS)
import numpy as np
try:
    from .interactions import MAX_PAIRS, design as interaction_design
    from .leaf_fit import compile_trees, evaluate_trees, validate_trees
    from .learned_head import LearnedHead
    from .projection import (evaluate_local_bank, prepare_bank, prepare_local_bank,
                             projection_columns, validate_banks, validate_local_banks)
except ImportError:
    from interactions import MAX_PAIRS, design as interaction_design
    from leaf_fit import compile_trees, evaluate_trees, validate_trees
    from learned_head import LearnedHead
    from projection import (evaluate_local_bank, prepare_bank, prepare_local_bank,
                            projection_columns, validate_banks, validate_local_banks)

PARAMETERS = ("w1", "b1", "w2", "b2")
FORMAT = "contest.cpu-mlp.v1"
MAX_CHECKPOINT_BYTES = 16 * 1024 * 1024
MAX_SCOPES = 3


def _regression_weights(error, overestimate_weight):
    return np.where(error > 0, float(overestimate_weight), 1.0)


class Model:
    def __init__(self, task, paths, classes, x, y, *, hidden=32, seed=42, learning_rate=.003, batch_size=128):
        if task not in ("classification", "regression") or not 1 <= hidden <= 128:
            raise ValueError("invalid model configuration")
        if x.ndim != 2 or x.shape[1] != len(paths):
            raise ValueError("feature schema mismatch")
        output = len(classes) if task == "classification" else 1
        if task == "classification" and (len(classes) < 2 or len(set(classes)) != len(classes)):
            raise ValueError("classification needs distinct classes")
        count = x.shape[1] * hidden + hidden + hidden * output + output
        if count >= 100000:
            raise ValueError("reference baseline must have fewer than 100,000 parameters")
        rng = np.random.default_rng(seed)
        self.params = {"w1": rng.normal(0, math.sqrt(1 / x.shape[1]), (x.shape[1], hidden)),
                       "b1": np.zeros(hidden), "w2": rng.normal(0, math.sqrt(1 / hidden), (hidden, output)),
                       "b2": np.zeros(output)}
        self.first = {key: np.zeros_like(value) for key, value in self.params.items()}
        self.second = {key: np.zeros_like(value) for key, value in self.params.items()}
        self.mean = x.mean(axis=0)
        self.scale = x.std(axis=0)
        self.scale[self.scale < 1e-12] = 1
        self.learned = None
        self.scopes = ()
        self.meta = {"format": FORMAT, "device": "cpu", "task": task, "paths": paths,
                     "classes": list(classes), "hidden": hidden, "seed": seed, "epochs": 0, "steps": 0,
                     "learning_rate": learning_rate, "batch_size": batch_size, "parameter_count": count,
                     "target_mean": float(y.mean()) if task == "regression" else 0.0,
                     "target_scale": max(float(y.std()), 1.0) if task == "regression" else 1.0}
        self.validate()

    def validate(self):
        m = self.meta
        if m.get("format") != FORMAT or m.get("device") != "cpu" or m.get("task") not in ("classification", "regression"):
            raise ValueError("unsupported checkpoint")
        for name in ("seed", "epochs", "steps", "hidden", "batch_size", "parameter_count"):
            if type(m.get(name)) is not int or m[name] < 0:
                raise ValueError("invalid checkpoint integer")
        if not 1 <= m["hidden"] <= 128 or not 1 <= m["batch_size"] <= 65536 or not 0 < m["parameter_count"] < 100000:
            raise ValueError("invalid checkpoint architecture")
        if not 0 <= m["seed"] < 2**32:
            raise ValueError("seed must fit an unsigned 32-bit integer")
        if not isinstance(m.get("paths"), list) or not 1 <= len(m["paths"]) <= 4096 or any(not isinstance(p, str) for p in m["paths"]) or len(set(m["paths"])) != len(m["paths"]):
            raise ValueError("invalid checkpoint feature schema")
        classes = m.get("classes")
        if not isinstance(classes, list) or any(not isinstance(c, str) or not c for c in classes) or len(set(classes)) != len(classes):
            raise ValueError("invalid checkpoint classes")
        if (m["task"] == "classification" and len(classes) < 2) or (m["task"] == "regression" and classes):
            raise ValueError("invalid checkpoint classes")
        for name in ("learning_rate", "target_mean", "target_scale"):
            if isinstance(m.get(name), bool) or not isinstance(m.get(name), (float, int)) or not math.isfinite(m[name]):
                raise ValueError("invalid checkpoint numeric state")
        if not 0 < m["learning_rate"] <= 1 or m["target_scale"] <= 0:
            raise ValueError("invalid optimizer/scaler state")
        weight = m.get("overestimate_weight", 1.0)
        if (isinstance(weight, bool) or not isinstance(weight, (float, int))
                or not math.isfinite(weight) or not 1 <= weight <= 10):
            raise ValueError("invalid overestimate weight")
        input_size, hidden = len(m["paths"]), m["hidden"]
        for name in ("linear_residual", "absolute_residual"):
            residual = m.get(name)
            if residual is not None and (
                    m["task"] != "regression" or not isinstance(residual, list)
                    or len(residual) != input_size
                    or any(type(value) not in (int, float) or not math.isfinite(value)
                           for value in residual)):
                raise ValueError("invalid regression residual")
        correction = m.get("classification_residual")
        if correction is not None:
            values = np.asarray(correction, dtype=np.float64)
            if (m["task"] != "classification" or values.shape != (input_size, len(classes))
                    or m["parameter_count"] + values.size >= 100000 or not np.all(np.isfinite(values))):
                raise ValueError("invalid classification residual")
        interactions = m.get("sensor_interactions")
        if interactions is not None:
            if (m["task"] != "regression" or not isinstance(interactions, list)
                    or len(interactions) > MAX_PAIRS
                    or any(not isinstance(row, list) or len(row) != 3
                           or type(row[0]) is not int or type(row[1]) is not int
                           or not 0 <= row[0] <= row[1] < input_size
                           or type(row[2]) not in (float, int) or not math.isfinite(row[2])
                           for row in interactions)
                    or len({tuple(row[:2]) for row in interactions}) != len(interactions)):
                raise ValueError("invalid sensor interaction coefficients")
        banks = m.get("projection_residuals")
        if banks is not None:
            validate_banks(banks, input_size, m["task"])
        scoped = m.get("local_projection_residuals")
        if scoped is not None:
            validate_local_banks(scoped, input_size, hidden, m["task"])
        trees = m.get("leaf_residuals")
        if trees is not None:
            validate_trees(trees, input_size, m["task"])
        bank_cost = sum(len(bank["center"]) + sum(map(len, bank["axes"])) + len(bank["weights"])
                        for bank in [*(banks or []), *(scoped or [])])
        bank_cost += (input_size + hidden + 2) * len(scoped or [])
        residual_cost = sum(len(m.get(key) or []) for key in ("linear_residual", "absolute_residual"))
        residual_cost += bank_cost + 8 * len(trees or []) + len(interactions or [])
        if m["parameter_count"] + residual_cost >= 100000:
            raise ValueError("regression residual parameter budget exceeded")
        output = len(classes) if m["task"] == "classification" else 1
        shapes = {"w1": (input_size, hidden), "b1": (hidden,), "w2": (hidden, output), "b2": (output,)}
        for group in (self.params, self.first, self.second):
            if set(group) != set(PARAMETERS):
                raise ValueError("checkpoint tensors missing")
            for name, shape in shapes.items():
                if group[name].shape != shape or group[name].dtype != np.dtype("float64") or not np.all(np.isfinite(group[name])):
                    raise ValueError("checkpoint tensor shape or values invalid")
        if sum(value.size for value in self.params.values()) != m["parameter_count"]:
            raise ValueError("checkpoint parameter count mismatch")
        if self.mean.dtype != np.dtype("float64") or self.scale.dtype != np.dtype("float64") or self.mean.shape != (input_size,) or self.scale.shape != (input_size,) or not np.all(np.isfinite(self.mean)) or not np.all(np.isfinite(self.scale)) or np.any(self.scale <= 0):
            raise ValueError("checkpoint normalization invalid")
        if any(np.any(value < 0) for value in self.second.values()):
            raise ValueError("invalid Adam second moment")
        if self.learned is not None:
            self.learned.validate(input_size, len(classes))
            if ("route_coef" in self.learned.tensors
                    or self.learned.config["kind"] in ("calibration", "prior_calibration")):
                raise ValueError("a global head cannot depend on routing or a fitted continuation")
        if len(self.scopes) > MAX_SCOPES:
            raise ValueError("too many drift adapters")
        for head in self.scopes:
            head.validate(input_size, len(classes))

    def normalized(self, x):
        if x.ndim != 2 or x.shape[1] != len(self.meta["paths"]) or not np.all(np.isfinite(x)):
            raise ValueError("invalid feature matrix")
        return np.clip((x - self.mean) / self.scale, -10, 10)

    def forward(self, x):
        hidden = np.tanh(x @ self.params["w1"] + self.params["b1"])
        logits = hidden @ self.params["w2"] + self.params["b2"]
        residual = self._residual_array("linear_residual")
        if residual is not None:
            logits[:, 0] += x @ residual
        absolute = self._residual_array("absolute_residual")
        if absolute is not None:
            logits[:, 0] += np.abs(x) @ absolute
        classification = self._residual_array("classification_residual")
        if classification is not None:
            logits += x @ classification
        extra = self.meta.get("sensor_interactions")
        if extra:
            cached = getattr(self, "_interaction_cache", None)
            if cached is None or cached[0] is not extra:
                pairs = np.asarray([value[:2] for value in extra], dtype=np.intp)
                weights = np.asarray([value[2] for value in extra], dtype=np.float64)
                cached = self._interaction_cache = (extra, pairs, weights)
            logits[:, 0] += interaction_design(x, cached[1]) @ cached[2]
        banks = self.meta.get("projection_residuals")
        if banks:
            cached = getattr(self, "_projection_cache", None)
            if cached is None or cached[0] is not banks:
                cached = self._projection_cache = (banks, [prepare_bank(bank) for bank in banks])
            for center, axes, pairs, coefficients in cached[1]:
                logits[:, 0] += projection_columns(x, center, axes, pairs) @ coefficients
        trees = self.meta.get("leaf_residuals")
        if trees:
            cached = getattr(self, "_leaf_cache", None)
            if cached is None or cached[0] is not trees:
                cached = self._leaf_cache = (trees, compile_trees(trees))
            logits[:, 0] += evaluate_trees(x, *cached[1])
        scoped = self.meta.get("local_projection_residuals")
        if scoped:
            cached = getattr(self, "_local_projection_cache", None)
            if cached is None or cached[0] is not scoped:
                cached = self._local_projection_cache = (scoped, [prepare_local_bank(bank) for bank in scoped])
            for bank in cached[1]:
                logits[:, 0] += evaluate_local_bank(x, hidden, bank)
        return hidden, logits

    def _residual_array(self, name):
        data = self.meta.get(name)
        if data is None:
            return None
        if not hasattr(self, "_residual_cache"):
            self._residual_cache = {}
        pair = self._residual_cache.get(name)
        if pair is None or pair[0] is not data:
            pair = (data, np.asarray(data, dtype=np.float64))
            self._residual_cache[name] = pair
        return pair[1]

    def fit(self, x, y, epochs, *, sample_weight=None, deadline=None):
        return self.fit_normalized(self.normalized(x), y, epochs,
                                   sample_weight=sample_weight, deadline=deadline)

    def fit_normalized(self, x, y, epochs, *, sample_weight=None, deadline=None):
        if type(epochs) is not int or not 1 <= epochs <= 10000:
            raise ValueError("epochs must be between 1 and 10000")
        if y.shape != (len(x),) or not len(x):
            raise ValueError("target shape mismatch")
        if self.meta["task"] == "regression":
            target = (y - self.meta["target_mean"]) / self.meta["target_scale"]
        else:
            if np.any(y < 0) or np.any(y >= len(self.meta["classes"])):
                raise ValueError("unknown class")
            target = y
        epoch_losses = []
        for _ in range(epochs):
            # Epoch-indexed shuffling makes split/resumed execution reproduce a continuous run.
            rng = np.random.default_rng(np.random.SeedSequence([self.meta["seed"], self.meta["epochs"]]))
            order = rng.permutation(len(x))
            loss_sum = 0.0
            for start in range(0, len(order), self.meta["batch_size"]):
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutError("local training budget exhausted")
                indices = order[start:start + self.meta["batch_size"]]
                batch, expected = x[indices], target[indices]
                hidden, logits = self.forward(batch)
                weight = None if sample_weight is None else sample_weight[indices]
                denominator = len(indices) if weight is None else weight.sum()
                if self.meta["task"] == "classification":
                    logits -= logits.max(axis=1, keepdims=True)
                    probabilities = np.exp(logits)
                    probabilities /= probabilities.sum(axis=1, keepdims=True)
                    loss = np.log(np.maximum(probabilities[np.arange(len(indices)), expected], 1e-300))
                    loss_sum -= float(loss.sum() if weight is None else loss @ weight)
                    delta = probabilities
                    delta[np.arange(len(indices)), expected] -= 1
                    if weight is not None:
                        delta *= weight[:, None]
                    delta /= denominator
                else:
                    error = logits[:, 0] - expected
                    weights = _regression_weights(
                        error, self.meta.get("overestimate_weight", 1.0))
                    if weight is not None:
                        weights *= weight
                    loss_sum += float(np.sum(weights * error ** 2))
                    delta = (2 * weights * error / denominator)[:, None]
                gradients = {"w2": hidden.T @ delta, "b2": delta.sum(axis=0)}
                hidden_delta = (delta @ self.params["w2"].T) * (1 - hidden ** 2)
                gradients.update(w1=batch.T @ hidden_delta, b1=hidden_delta.sum(axis=0))
                norm = math.sqrt(sum(float(np.sum(g * g)) for g in gradients.values()))
                if not math.isfinite(norm):
                    raise ValueError("nonfinite gradient")
                self.meta["steps"] += 1
                for name, gradient in gradients.items():
                    gradient *= min(1.0, 5.0 / max(norm, 1e-12))
                    self.first[name] = .9 * self.first[name] + .1 * gradient
                    self.second[name] = .999 * self.second[name] + .001 * gradient ** 2
                    first = self.first[name] / (1 - .9 ** self.meta["steps"])
                    second = self.second[name] / (1 - .999 ** self.meta["steps"])
                    self.params[name] -= self.meta["learning_rate"] * first / (np.sqrt(second) + 1e-8)
                if not all(np.all(np.isfinite(p)) for p in self.params.values()):
                    raise ValueError("nonfinite model state")
            self.meta["epochs"] += 1
            epoch_losses.append(loss_sum / len(x))
        self.validate()
        return epoch_losses

    def predict(self, x):
        ordinary = self.predict_normalized(self.normalized(x))
        scale = self.meta["target_scale"]
        result = (ordinary if self.learned is None else self.learned.predict(x, ordinary, scale))
        for head in self.scopes:
            alpha = head.gate(x)
            take = alpha > 1e-5
            if not np.any(take):
                continue
            anchor = result if head.config["kind"] in ("calibration", "prior_calibration") else ordinary
            fitted = head.response(x[take], anchor[take], scale)
            blend = alpha[take, None] if result.ndim == 2 else alpha[take]
            if result is ordinary:
                result = result.copy()
            result[take] += blend * (fitted - result[take])
        return result

    def predict_normalized(self, x):
        _, logits = self.forward(x)
        if self.meta["task"] == "classification":
            logits -= logits.max(axis=1, keepdims=True)
            result = np.exp(logits)
            return result / result.sum(axis=1, keepdims=True)
        return np.maximum(0, logits[:, 0] * self.meta["target_scale"] + self.meta["target_mean"])

    def save(self, path):
        self.validate()
        metadata = dict(self.meta)
        arrays = {**self.params, **{"adam_first_" + k: v for k, v in self.first.items()},
                  **{"adam_second_" + k: v for k, v in self.second.items()}, "mean": self.mean, "scale": self.scale}
        if self.learned is not None:
            metadata["learned_head"] = self.learned.config
            arrays.update({"head_" + key: value for key, value in self.learned.tensors.items()})
        if self.scopes:
            metadata["stage_heads"] = [head.config for head in self.scopes]
            for index, head in enumerate(self.scopes):
                arrays.update({f"scope_{index}_{key}": value for key, value in head.tensors.items()})
        arrays["metadata"] = np.array(json.dumps(metadata, sort_keys=True, separators=(",", ":"), allow_nan=False))
        # Fixed ZIP metadata avoids changing the identity solely because of wall-clock time.
        with Path(path).open("xb") as stream, zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_STORED) as archive:
            for name in sorted(arrays):
                buffer = io.BytesIO()
                np.lib.format.write_array(buffer, arrays[name], allow_pickle=False)
                info = zipfile.ZipInfo(name + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
                info.external_attr = 0o600 << 16
                archive.writestr(info, buffer.getvalue())

    @classmethod
    def load(cls, path):
        path = Path(path)
        if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_CHECKPOINT_BYTES:
            raise ValueError("checkpoint must be a regular file no larger than 16 MiB")
        expected = {*PARAMETERS, *("adam_first_" + k for k in PARAMETERS), *("adam_second_" + k for k in PARAMETERS), "mean", "scale", "metadata"}
        with zipfile.ZipFile(path) as archive:
            names = [entry.filename for entry in archive.infolist()]
            extras = set(names) - {name + ".npy" for name in expected}
            if (len(set(names)) != len(names) or len(names) - len(extras) != len(expected)
                    or len(extras) > 20 * (1 + MAX_SCOPES)
                    or any(not n.startswith(("head_", "scope_")) or not n.endswith(".npy") for n in extras)
                    or sum(e.file_size for e in archive.infolist()) > MAX_CHECKPOINT_BYTES):
                raise ValueError("invalid checkpoint archive")
        with np.load(path, allow_pickle=False) as arrays:
            model = cls.__new__(cls)
            metadata = arrays["metadata"]
            if metadata.ndim != 0 or metadata.dtype.kind != "U":
                raise ValueError("invalid checkpoint metadata")
            model.meta = json.loads(str(metadata))
            head = model.meta.pop("learned_head", None)
            scopes = model.meta.pop("stage_heads", [])
            if not isinstance(scopes, list) or len(scopes) > MAX_SCOPES:
                raise ValueError("invalid drift adapter metadata")

            def unpack(prefix, descriptor):
                keys = {name for name in extras if name.startswith(prefix)}
                if bool(keys) != (descriptor is not None):
                    raise ValueError("checkpoint descriptor and arrays differ")
                if descriptor is None:
                    return None
                tensors = {name[len(prefix):-4]: arrays[name[:-4]] for name in keys}
                extras.difference_update(keys)
                fitted = LearnedHead(descriptor, tensors)
                fitted.validate(len(model.meta["paths"]), len(model.meta["classes"]))
                return fitted

            try:
                model.learned = unpack("head_", head)
                model.scopes = tuple(unpack(f"scope_{i}_", cfg) for i, cfg in enumerate(scopes))
                if extras or any(scope is None for scope in model.scopes):
                    raise ValueError("unexpected checkpoint arrays")
            except (KeyError, TypeError, IndexError, AttributeError) as exc:
                raise ValueError("invalid learned checkpoint") from exc
            model.params = {k: arrays[k].copy() for k in PARAMETERS}
            model.first = {k: arrays["adam_first_" + k].copy() for k in PARAMETERS}
            model.second = {k: arrays["adam_second_" + k].copy() for k in PARAMETERS}
            model.mean, model.scale = arrays["mean"].copy(), arrays["scale"].copy()
        model.validate()
        return model


def checkpoint_digest(path):
    return "sha256:" + hashlib.sha256(Path(path).read_bytes()).hexdigest()
