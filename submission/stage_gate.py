"""Compare predictions on the same authorized public projection."""
from dataclasses import dataclass
import math

import numpy as np

from baselines.train import _nasa_score


def metric_name(key):
    key = "".join(char for char in str(key).lower() if char.isalnum())
    if "nasa" in key:
        return "nasa_asymmetric_score"
    if key in ("overestimatep95", "overestimatep99", "overestimatemax", "signedbias"):
        return {"overestimatep95": "overestimate_p95", "overestimatep99": "overestimate_p99",
                "overestimatemax": "overestimate_max", "signedbias": "signed_bias"}[key]
    if key in ("accuracy", "acc", "准确率") or key.startswith("accuracy准确率"):
        return "accuracy"
    if (key in ("macrof1", "macrof1score", "f1macro", "宏平均f1")
            or key.startswith("macrof1宏平均")):
        return "macro_f1"
    for name, translated, expanded in (
            ("rmse", "均方根误差", "rootmeansquarederror"),
            ("mae", "平均绝对误差", "meanabsoluteerror")):
        if key in (name, translated, expanded, name + "minutes", name + "cycles") or key.startswith(name + translated):
            return name
    return key


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def summary_metrics(receipt):
    if not isinstance(receipt, dict):
        return {}
    summary = receipt.get("summary")
    sources = (summary.get("metrics"), receipt.get("metrics")) if isinstance(summary, dict) else (receipt.get("metrics"),)
    known = {"accuracy", "macro_f1", "rmse", "mae", "nasa_asymmetric_score",
             "overestimate_p95", "overestimate_p99", "overestimate_max", "signed_bias"}
    result = {}
    for data in reversed(sources):
        if isinstance(data, dict) and data:
            for name, value in data.items():
                key = metric_name(name)
                if isinstance(value, dict):
                    value = value.get("value")
                if (key in known and number(value) and (value >= 0 or key == "signed_bias")
                        and (key not in ("accuracy", "macro_f1") or value <= 1)):
                    result[key] = float(value)
    return result


def stage_parent_metrics(rnd, validation_sha, history=()):
    """Reject previous-stage metrics, even when they describe the correct artifact."""
    frame = rnd.frame
    parent_id = rnd.parent.artifact_id
    current = frame.get("current_validation")
    if (isinstance(current, dict)
            and current.get("artifact_id", current.get("parent_artifact_id")) == parent_id
            and current.get("stage_id", rnd.stage_id) == rnd.stage_id
            and current.get("round_index", rnd.round_index) == rnd.round_index):
        bound_hash = current.get("validation_sha256")
        if not bound_hash or bound_hash == validation_sha:
            return summary_metrics(current)
    receipt = rnd.parent.receipt
    summary = receipt.get("summary")
    if isinstance(summary, dict):
        bound_hash = summary.get("validation_sha256")
        if bound_hash == validation_sha or (
                bound_hash is None and rnd.stage_id and summary.get("stage_id") == rnd.stage_id
                and summary.get("round_index") == rnd.round_index):
            return summary_metrics(receipt)
        # An earlier receipt can still be current when the frozen stage and
        # the mounted validation projection are both unchanged.
        if bound_hash is None and history and rnd.stage_id and summary.get("stage_id") == rnd.stage_id:
            previous = history[-1]
            config = previous.get("configuration") or {}
            metrics = summary_metrics(receipt)
            if (previous.get("selected_artifact_id") == parent_id
                    and previous.get("round_index") == summary.get("round_index") == rnd.round_index - 1
                    and config.get("stage_id") == rnd.stage_id
                    and config.get("validation_sha256") == validation_sha
                    and config.get("selected_source") == "candidate"
                    and config.get("selected_platform_metrics") == metrics):
                return metrics
    return {}


@dataclass
class Score:
    metrics: dict
    cohorts: dict
    losses: np.ndarray | None = None


def nasa_allowance(old_rmse, new_rmse):
    return min(.045, .38 * max(0., old_rmse - new_rmse) / max(1e-9, old_rmse))


def primary_metric(metric, predicted, expected, classes):
    if metric in ("accuracy", "macro_f1"):
        labels = predicted.argmax(axis=1)
        correct = labels == expected
        if metric == "accuracy":
            return float(correct.mean())
        counts = np.bincount(labels, minlength=classes) + np.bincount(expected, minlength=classes)
        true_positives = np.bincount(labels[correct], minlength=classes)
        present = counts > 0
        return float(np.mean(2 * true_positives[present] / counts[present]))
    error = predicted - expected
    if metric == "rmse":
        return float(np.sqrt((error ** 2).mean()))
    if metric == "mae":
        return float(np.abs(error).mean())
    if metric == "nasa_asymmetric_score":
        return _nasa_score(predicted, expected)
    raise ValueError("unsupported primary metric")


class StageGate:
    def __init__(self, profile, metric, direction, train, validation, parent, *, objective=False):
        self.profile, self.metric, self.direction = profile, metric, direction
        self.objective = objective
        self.y = validation["y"]
        self.low_rul = self.y <= np.quantile(train["y"], .30) if profile != "A" else None
        self.classes = len(parent.meta["classes"])
        self.cohorts = {}
        if profile == "A":
            for i, name in enumerate(parent.meta["classes"]):
                self._add_cohort("class:" + name, self.y == i, 12)
        elif self.low_rul is not None:
            self._add_cohort("short_rul", self.low_rul, 12)
            self._add_cohort("long_rul", self.y >= np.quantile(train["y"], .70), 12)

        # Probe the most shifted feature with enough examples on both sides.
        # Select the partition without looking at validation labels.
        x = train["x"]
        vx = validation["x"]
        center = np.median(x, axis=0)
        spread = np.std(x, axis=0)
        moved = np.abs(np.median(vx, axis=0) - center) / np.maximum(spread, .1 * parent.scale)
        if len(vx) >= 64:
            for feature in np.argsort(-moved, kind="stable"):
                lower = vx[:, feature] <= center[feature]
                if 24 <= int(lower.sum()) <= len(vx) - 24:
                    self._add_cohort("feature_low", lower, 24)
                    self._add_cohort("feature_high", ~lower, 24)
                    break
        parent_shift = np.abs(center - parent.mean) / parent.scale
        self.shift = float(max(np.median(np.minimum(moved, 100)),
                               np.quantile(np.minimum(parent_shift, 100), .90)))
        self.out_of_range = float(np.mean(np.abs((x - parent.mean) / parent.scale) > 5))

    def _add_cohort(self, name, mask, minimum):
        if int(np.sum(mask)) >= minimum:
            self.cohorts[name] = mask

    def score(self, predicted):
        if not np.all(np.isfinite(predicted)):
            raise ValueError("nonfinite predictions")
        if self.profile == "A":
            labels = predicted.argmax(axis=1)
            correct = labels == self.y
            macro = primary_metric("macro_f1", predicted, self.y, self.classes)
            return Score({"macro_f1": macro, "accuracy": float(correct.mean())},
                         {key: float(correct[mask].mean()) for key, mask in self.cohorts.items()},
                         (~correct).astype(np.float64))
        error = predicted - self.y
        squared = error ** 2
        rmse = float(np.sqrt(squared.mean()))
        metrics = {"rmse": rmse, "mae": float(np.abs(error).mean())}
        if self.profile == "C":
            metrics["nasa_asymmetric_score"] = _nasa_score(predicted, self.y)
            metrics["overestimate_p95"] = float(np.quantile(np.maximum(error, 0), .95))
            metrics["overestimate_p99"] = float(np.quantile(np.maximum(error, 0), .99))
            metrics["overestimate_max"] = float(max(0., error.max()))
            metrics["signed_bias"] = float(error.mean())
        return Score(metrics, {key: float(np.sqrt(squared[mask].mean()))
                               for key, mask in self.cohorts.items()}, squared)

    def gain(self, proposed, previous):
        change = proposed.metrics[self.metric] - previous.metrics[self.metric]
        return change if self.direction == "higher" else -change

    def _paired_group_harm(self, proposed, previous, name, margin, scale):
        if proposed.losses is None or previous.losses is None:
            return True
        delta = proposed.losses[self.cohorts[name]] - previous.losses[self.cohorts[name]]
        if len(delta) < 12:
            return True
        # When a measured group decline fits within noise, retain only a
        # modest exception to its usual tolerance. Never waive a large change.
        return float(delta.mean()) - 1.28 * float(delta.std(ddof=1)) / np.sqrt(len(delta)) > margin * scale

    def cohort_guard(self, proposed, previous):
        if getattr(self, "objective", False):
            return self._objective_cohorts(proposed, previous)
        weak_groups = 0
        gain = self.gain(proposed, previous)
        for name, score in proposed.cohorts.items():
            base = previous.cohorts[name]
            if self.profile == "A":
                tolerance = max(.03, 1 / int(self.cohorts[name].sum()))
                difference = base - score
                hard_limit, scale, big_gain = max(.077, tolerance), 1., gain >= .012
            else:
                primary = previous.metrics["rmse"]
                tolerance = max(.06 * base, .012 * primary, 1e-7)
                difference = score - base
                hard_limit = max(.137 * base, .035 * primary, tolerance)
                scale, big_gain = max(2 * base, tolerance), gain >= .05 * primary
            if difference <= tolerance + 1e-10:
                continue
            if (not big_gain or weak_groups or difference > hard_limit
                    or self._paired_group_harm(proposed, previous, name, tolerance, scale)):
                return "cohort_floor:" + name
            weak_groups += 1
        return "passed"

    def _objective_cohorts(self, proposed, previous):
        gain = self.gain(proposed, previous)
        aggregate = max(1e-9, previous.metrics[self.metric])
        for name, after in proposed.cohorts.items():
            before = previous.cohorts[name]
            if self.profile == "A":
                margin = max(.037, 1 / int(self.cohorts[name].sum()))
                hard = margin + min(.095, 1.3 * max(0., gain))
                harm, scale = before - after, 1.
            else:
                margin = max(.067 * before, .027 * aggregate)
                hard = margin + min(.23 * aggregate, .085 * before + .80 * max(0., gain))
                harm, scale = after - before, max(2 * before, 2 * margin)
            if harm > hard + 1e-9 or (
                    harm > margin and harm > margin + .65 * max(0., gain)
                    and self._paired_group_harm(proposed, previous, name, margin, scale)):
                return "cohort_floor:" + name
        return "passed"

    def _engine_guard(self, new, old):
        gain = max(0., old["rmse"] - new["rmse"])
        relative = gain / max(1e-9, old["rmse"])
        old_tail = old.get("overestimate_p95")
        new_tail = new.get("overestimate_p95")
        recovery = (
            relative >= .075 and old.get("signed_bias", 0) < -.30 * old["rmse"]
            and new_tail is not None and new_tail <= 1.70 * new["rmse"] + 3.
            and new.get("overestimate_p99", float("inf")) <= 2.8 * new["rmse"] + 4.
        )
        if old_tail is not None and new_tail is not None:
            if not recovery and new_tail > max(7., old_tail * 1.14 + .35 * gain + 2.):
                return "overestimate_tail"
            new_p99, old_p99 = new.get("overestimate_p99"), old.get("overestimate_p99")
            if (not recovery and new_p99 is not None and old_p99 is not None
                    and new_p99 > max(12., 1.22 * old_p99 + .50 * gain + 4.)):
                return "overestimate_tail"
        old_nasa = old.get("nasa_asymmetric_score")
        new_nasa = new.get("nasa_asymmetric_score")
        if old_nasa is not None and new_nasa is not None:
            observed_tail_safe = (gain > 0 and old_tail is not None and new_tail is not None
                                  and new_tail <= old_tail and new["rmse"] < old["rmse"] * .999)
            base_allowance = .72 if observed_tail_safe else .30
            allowance = min(2.8 if recovery else 1.3, base_allowance + (11 if recovery else 5.5) * relative)
            if new_nasa > (1 + allowance) * old_nasa + 1e-8:
                safer_error_distribution = (
                    relative >= .028 and observed_tail_safe
                    and new.get("overestimate_p99", float("inf")) <= 1.045 * old.get("overestimate_p99", 0.) + 2.
                    and new.get("overestimate_max", float("inf")) <= 1.09 * old.get("overestimate_max", 0.) + 3.
                )
                if not safer_error_distribution:
                    return "nasa_stability_veto"
        return "passed"

    def paired_support(self, candidate, parent, minimum):
        """Detect improvements supported by disjoint blocks of the release."""
        if candidate.losses is None or parent.losses is None or len(candidate.losses) < 72:
            return False
        earlier = parent.metrics[self.metric]
        if self.gain(candidate, parent) < minimum * max(earlier, 1e-9):
            return False
        difference = parent.losses - candidate.losses
        uncertainty = float(difference.std(ddof=1)) / np.sqrt(len(difference))
        groups = np.array_split(difference, 4)
        return (float(difference.mean()) > 1.10 * uncertainty
                and sum(bool(block.mean() > 0) for block in groups) >= 3)

    def check(self, proposed, previous, *, improve):
        """Protect aggregate and group performance before a promotion."""
        pm, old = proposed.metrics, previous.metrics
        if not all(number(value) for value in (*pm.values(), *proposed.cohorts.values())):
            return "nonfinite_metrics"
        gain = self.gain(proposed, previous)
        if gain < -1e-10:
            return "main_metric_degraded"

        if self.profile == "A":
            accuracy_loss = .004
            if getattr(self, "objective", False):
                accuracy_loss += min(.018, .38 * gain)
            if pm["accuracy"] < old["accuracy"] - accuracy_loss:
                return "accuracy_floor"
            if pm["macro_f1"] < old["macro_f1"] - .004:
                return "macro_f1_floor"
            meaningful = gain > .00015
        else:
            if pm["rmse"] > old["rmse"] * 1.000001 + 1e-8:
                return "rmse_floor"
            objective = getattr(self, "objective", False)
            mae_tolerance = .01 + (min(.05, .33 * gain / max(old["rmse"], 1e-9)) if objective else 0)
            if pm["mae"] > old["mae"] * (1 + mae_tolerance) + 1e-8:
                return "mae_floor"
            if self.profile == "C" and objective:
                status = self._engine_guard(pm, old)
                if status != "passed":
                    return status
            elif self.profile == "C":
                allowed_nasa = 1.000001 + nasa_allowance(old["rmse"], pm["rmse"])
                if pm["nasa_asymmetric_score"] > old["nasa_asymmetric_score"] * allowed_nasa + 1e-8:
                    return "nasa_stability_veto"
                tail_limit = old["overestimate_p95"] + max(.25, old["overestimate_p95"] * .025)
                if pm["overestimate_p95"] > tail_limit:
                    # Very low p95 can reflect systematic underprediction.
                    # Allow calibrated recovery only when overall asymmetric loss
                    # falls and the new positive tail is small on an absolute scale.
                    corrects_underestimate = (
                        old.get("signed_bias", 0) < -.4 * old["rmse"]
                        and pm["nasa_asymmetric_score"] < .90 * old["nasa_asymmetric_score"]
                        and pm["overestimate_p95"] < 1.75 * pm["rmse"]
                        and pm.get("overestimate_p99", float("inf")) < 2.9 * pm["rmse"]
                    )
                    if not corrects_underestimate:
                        return "overestimate_tail"
            nasa_gain = (self.profile == "C" and old["nasa_asymmetric_score"] > 0
                         and pm["nasa_asymmetric_score"] < .97 * old["nasa_asymmetric_score"])
            meaningful = gain > max(1e-8, .00035 * abs(old[self.metric])) or nasa_gain
        worst = self.cohort_guard(proposed, previous)
        if worst != "passed":
            return worst
        if improve and not meaningful:
            return "gain_below_minimum"
        return "passed"

    def rank(self, score, incumbent):
        metrics = score.metrics
        primary = -metrics[self.metric] if self.direction == "higher" else metrics[self.metric]
        if self.profile == "A":
            return primary, -metrics["accuracy"]
        if self.profile == "C" and self.metric == "rmse":
            nasa = metrics["nasa_asymmetric_score"]
            reference = incumbent.metrics
            relative = primary / max(1e-9, reference["rmse"])
            weight = .0025 if getattr(self, "objective", False) else .012
            return (relative + weight * (math.log1p(nasa) - math.log1p(reference["nasa_asymmetric_score"])),
                    metrics["mae"])
        return primary, metrics["mae"]


def _safe_across_groups(gate, candidate, parent):
    if not candidate.cohorts:
        return False
    measured = candidate.metrics
    before = parent.metrics
    gain = gate.gain(candidate, parent)
    if gate.profile == "A":
        return (gain >= .008 and measured["accuracy"] >= before["accuracy"] - .002
                and gate.cohort_guard(candidate, parent) == "passed")
    if gain < .022 * before[gate.metric] or measured["mae"] > before["mae"] * 1.001:
        return False
    if gain < .05 * before[gate.metric] and any(
            value > parent.cohorts[key] * 1.035 + 1e-8 for key, value in candidate.cohorts.items()):
        return False
    if gate.cohort_guard(candidate, parent) != "passed":
        return False
    if gate.profile == "C" and measured["nasa_asymmetric_score"] > before["nasa_asymmetric_score"]:
        return False
    return True


def _objective_platform_check(gate, metrics, parent_metrics, local_candidate, local_parent):
    key = gate.metric
    value = metrics.get(key)
    if value is None:
        return "candidate_metric_missing"
    previous = parent_metrics.get(key)
    if previous is not None:
        gain = value - previous if gate.direction == "higher" else previous - value
        if gain < -1e-8:
            return "platform_main_metric_degraded"
        if gate.profile == "A":
            current_accuracy, parent_accuracy = metrics.get("accuracy"), parent_metrics.get("accuracy")
            if current_accuracy is not None and parent_accuracy is not None:
                if current_accuracy < parent_accuracy - .004 - min(.018, .38 * gain):
                    return "platform_accuracy_floor"
        if gate.profile == "C" and "rmse" in metrics and "rmse" in parent_metrics:
            if gate._engine_guard(metrics, parent_metrics) != "passed":
                nasa = metrics.get("nasa_asymmetric_score")
                old_nasa = parent_metrics.get("nasa_asymmetric_score")
                measured_recovery = (gain >= .10 * previous and nasa is not None and old_nasa is not None
                                     and nasa <= old_nasa * 3.8 + 1e-8
                                     and gate._engine_guard(local_candidate.metrics,
                                                            local_parent.metrics) == "passed")
                if not measured_recovery:
                    return "platform_nasa_stability_veto"
        return "same_stage_platform"

    # Compare the receipt to the candidate's projection only. Other receipts
    # and the baseline can have been measured on a distinct sample cohort.
    local = local_candidate.metrics[key]
    parent = local_parent.metrics[key]
    tolerance = .005 if gate.profile == "A" else max(1e-7, .022 * local)
    if abs(value - local) <= tolerance:
        gain = value - parent if gate.direction == "higher" else parent - value
        return "paired_public" if gain >= -tolerance * .25 else "platform_main_metric_degraded"

    local_gain = gate.gain(local_candidate, local_parent)
    sufficient = .008 if gate.profile == "A" else .026 * parent
    if gate.profile == "A" and local_candidate.losses is not None and local_parent.losses is not None:
        differences = local_parent.losses - local_candidate.losses
        sufficient += .52 * float(differences.std()) / np.sqrt(len(differences))
    plausible = .16 if gate.profile == "A" else .55 * max(parent, local)
    if local_gain >= sufficient and abs(value - local) <= plausible:
        if gate.check(local_candidate, local_parent, improve=True) == "passed":
            return "robust_unpaired_projection"
    if (gate.profile == "C" and gate.metric == "rmse" and value > 0
            and .12 * local <= value <= 7.5 * max(local, parent)
            and gate.paired_support(local_candidate, local_parent, minimum=.075)
            and gate.check(local_candidate, local_parent, improve=True) == "passed"):
        # The receipt establishes that prediction ran. Pairwise evidence comes
        # from the mounted validation rows shared by both checkpoints.
        return "robust_public_disagreement"
    return "platform_projection_mismatch"


def platform_check(gate, metrics, same_stage_parent, local_candidate, local_parent):
    """Require a platform measurement. Use a platform delta only with a bound comparator."""
    if getattr(gate, "objective", False):
        return _objective_platform_check(gate, metrics, same_stage_parent, local_candidate, local_parent)
    key = gate.metric
    value = metrics.get(key)
    if value is None:
        return "candidate_metric_missing"
    if gate.profile == "C" and "nasa_asymmetric_score" not in metrics:
        return "candidate_nasa_missing"
    previous = same_stage_parent.get(key)
    if previous is not None:
        improvement = value - previous if gate.direction == "higher" else previous - value
        if improvement < -1e-8:
            return "platform_main_metric_degraded"
        for name, relative, absolute in (
            ("accuracy", 0, .004),
            ("mae", .01, 1e-8),
            ("nasa_asymmetric_score",
             .000001 + nasa_allowance(same_stage_parent.get("rmse", previous), metrics.get("rmse", value)),
             1e-8),
        ):
            if name not in metrics or name not in same_stage_parent:
                continue
            old = same_stage_parent[name]
            new = metrics[name]
            if name == "accuracy":
                if new < old - absolute:
                    return "platform_accuracy_floor"
            elif new > old * (1 + relative) + absolute:
                return "platform_" + name + "_floor"
        return "same_stage_platform"

    # A summary without a comparable parent cannot order two artifacts by itself.
    # Check that it is consistent with this candidate on the public projection.
    local = local_candidate.metrics[key]
    parent = local_parent.metrics[key]
    tolerance = max(.003 if gate.profile == "A" else .0, abs(local) * .015, 1e-7)
    if abs(value - local) > tolerance:
        # An unbound summary may use a distinct validation projection. Treat
        # it as evidence the artifact executed, not as a paired score.
        plausible = abs(value - local) <= (.16 if gate.profile == "A" else .43 * max(local, parent))
        if plausible and _safe_across_groups(gate, local_candidate, local_parent):
            return "robust_unpaired_projection"
        return "platform_projection_mismatch"
    gain = value - parent if gate.direction == "higher" else parent - value
    if gain < -(2e-4 if gate.profile == "A" else max(abs(parent) * .001, 1e-7)):
        if _safe_across_groups(gate, local_candidate, local_parent):
            return "robust_unpaired_projection"
        return "platform_main_metric_degraded"

    # NASA is a sum. Comparing against the paired public parent is meaningful
    # only when the receipt agrees with the candidate on that scale.
    if gate.profile == "C":
        name = "nasa_asymmetric_score"
        observed, expected = metrics[name], local_candidate.metrics[name]
        if abs(observed - expected) > max(.025 * expected, 1e-7):
            if _safe_across_groups(gate, local_candidate, local_parent):
                return "robust_unpaired_projection"
            return "platform_nasa_projection_mismatch"
        if observed > local_parent.metrics[name] * (1.001 + nasa_allowance(parent, local)) + 1e-7:
            return "platform_nasa_stability_veto"
    return "paired_public"
