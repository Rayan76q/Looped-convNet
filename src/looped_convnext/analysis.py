"""Shard result merging, paired statistical tests, and H1/H2/H3 hypothesis evaluation."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, Generic, Literal, TypeVar

from looped_convnext.probes import (
    VALID_PROBE_TARGET_SPLITS,
    PerImagePrediction,
    ProbeResult,
    ProbeTargetSplit,
)
from looped_convnext.shard_runner import (
    CIFAR10_SWEEP_SAMPLE_SIZES,
    DEFAULT_SWEEP_ARMS,
    PATHMNIST_SWEEP_SAMPLE_SIZES,
)
from looped_convnext.types import (
    ArtifactStore,
    RunResult,
    format_run_id,
    normalize_seeds,
    require_finite,
)

Verdict = Literal["confirmed", "refuted", "inconclusive"]
AccuracyMetric = Literal["ema_test_acc", "test_acc"]
ArtifactKind = Literal["metrics", "probe"]
HypothesisId = Literal["H1", "H2", "H3"]

VALID_ACCURACY_METRICS: tuple[AccuracyMetric, ...] = ("ema_test_acc", "test_acc")
DEFAULT_SWEEP_SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)

_STANDARD_MCNEMAR_PAIRS: tuple[tuple[str, str], ...] = (
    ("Looped", "Distinct"),
    ("Looped", "Narrow"),
    ("Looped", "Short"),
    ("Looped-SpatialUntied", "Looped"),
)

_T = TypeVar("_T")


@dataclass(frozen=True)
class _SeenArtifact(Generic[_T]):
    item: _T
    payload: dict[str, Any]
    source: str


@dataclass(frozen=True)
class _ProbeGroupKey:
    dataset: str
    sample_size: int
    seed: int
    target_split: ProbeTargetSplit
    use_ema: bool


@dataclass(frozen=True)
class _ProbeLogicalKey:
    group: _ProbeGroupKey
    arm: str


def _validate_confidence(confidence: float, *, name: str = "confidence") -> float:
    if not math.isfinite(confidence) or not 0.0 < confidence < 1.0:
        raise ValueError(f"{name} must be strictly in (0, 1), got {confidence!r}")
    return confidence


def _validate_sample_size_bounds(
    scarce_sample_size: int | None,
    full_sample_size: int | None,
) -> None:
    if scarce_sample_size is not None and scarce_sample_size <= 0:
        raise ValueError(f"scarce_sample_size must be positive, got {scarce_sample_size}")
    if full_sample_size is not None and full_sample_size <= 0:
        raise ValueError(f"full_sample_size must be positive, got {full_sample_size}")
    if (
        scarce_sample_size is not None
        and full_sample_size is not None
        and scarce_sample_size >= full_sample_size
    ):
        raise ValueError(
            f"scarce_sample_size ({scarce_sample_size}) must be smaller than "
            f"full_sample_size ({full_sample_size})"
        )


def _validate_expected_arms(arms: Sequence[str] | None) -> tuple[str, ...]:
    if arms is None:
        return DEFAULT_SWEEP_ARMS
    resolved = tuple(arms)
    if not resolved:
        raise ValueError("expected_arms must be non-empty")
    if any(not arm or arm != arm.strip() for arm in resolved):
        raise ValueError(f"expected_arms entries must be non-empty trimmed strings: {resolved!r}")
    if len(set(resolved)) != len(resolved):
        raise ValueError(f"expected_arms must not contain duplicates: {resolved!r}")
    return resolved


def _validate_expected_sample_sizes(sizes: Sequence[int] | None) -> tuple[int, ...] | None:
    if sizes is None:
        return None
    resolved = tuple(sizes)
    if not resolved:
        raise ValueError("expected_sample_sizes must be non-empty")
    for size in resolved:
        if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
            raise ValueError(f"expected_sample_sizes entries must be positive ints, got {size!r}")
    if len(set(resolved)) != len(resolved):
        raise ValueError(f"expected_sample_sizes must not contain duplicates: {resolved!r}")
    return tuple(sorted(resolved))


@dataclass(frozen=True)
class MergeConflict:
    """Conflicting duplicate JSON artifact detected across Shard stores."""

    artifact_kind: ArtifactKind
    artifact_id: str
    source_a: str
    source_b: str
    differing_fields: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize this conflict record to JSON-compatible primitives."""
        return {
            "artifact_kind": self.artifact_kind,
            "artifact_id": self.artifact_id,
            "source_a": self.source_a,
            "source_b": self.source_b,
            "differing_fields": list(self.differing_fields),
        }


class ShardMergeConflictError(ValueError):
    """Raised when merging Shards encounters conflicting duplicate artifact IDs or keys."""

    def __init__(self, conflicts: Sequence[MergeConflict]) -> None:
        self.conflicts: tuple[MergeConflict, ...] = tuple(conflicts)
        ids = ", ".join(f"{c.artifact_kind}:{c.artifact_id}" for c in self.conflicts)
        super().__init__(f"conflicting duplicate artifacts found while merging Shards: {ids}")


def _probe_summary_dict(probe: ProbeResult) -> dict[str, Any]:
    """Serialize a ProbeResult without embedding raw per-image prediction arrays."""
    payload = probe.to_dict()
    predictions = payload.pop("predictions", ())
    payload["num_predictions"] = len(predictions)
    return payload


@dataclass(frozen=True)
class MergedShardDataset:
    """Deterministic merged collection of Sweep Run metrics and filtered Probe outputs."""

    dataset: str
    runs: tuple[RunResult, ...]
    probes: tuple[ProbeResult, ...]
    expected_run_ids: tuple[str, ...]
    missing_run_ids: tuple[str, ...]
    unexpected_run_ids: tuple[str, ...]
    duplicate_identical_ids: tuple[str, ...]
    conflicts: tuple[MergeConflict, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize this merged dataset without embedding raw per-image predictions."""
        return {
            "dataset": self.dataset,
            "runs": [run.to_dict() for run in self.runs],
            "probes": [_probe_summary_dict(probe) for probe in self.probes],
            "expected_run_ids": list(self.expected_run_ids),
            "missing_run_ids": list(self.missing_run_ids),
            "unexpected_run_ids": list(self.unexpected_run_ids),
            "duplicate_identical_ids": list(self.duplicate_identical_ids),
            "conflicts": [conflict.to_dict() for conflict in self.conflicts],
        }


def _validate_run_result_finite(run: RunResult) -> None:
    require_finite(f"{run.run_id}.final_train_loss", run.final_train_loss)
    require_finite(f"{run.run_id}.val_loss", run.val_loss)
    require_finite(f"{run.run_id}.val_acc", run.val_acc)
    require_finite(f"{run.run_id}.ema_val_loss", run.ema_val_loss)
    require_finite(f"{run.run_id}.ema_val_acc", run.ema_val_acc)
    require_finite(f"{run.run_id}.wall_seconds", run.wall_seconds)
    for field_name in ("test_loss", "test_acc", "ema_test_loss", "ema_test_acc", "peak_vram_mb"):
        value = getattr(run, field_name)
        if value is not None:
            require_finite(f"{run.run_id}.{field_name}", float(value))


def _validate_probe_result_finite(probe: ProbeResult) -> None:
    require_finite(f"{probe.probe_id}.target_accuracy", probe.target_accuracy)
    require_finite(f"{probe.probe_id}.target_loss", probe.target_loss)
    require_finite(f"{probe.probe_id}.wall_seconds", probe.wall_seconds)
    require_finite(
        f"{probe.probe_id}.stage3_residual_multiplier", probe.stage3_residual_multiplier
    )
    require_finite(f"{probe.probe_id}.trajectory.straightness", probe.trajectory.straightness)
    require_finite(
        f"{probe.probe_id}.calibration.fitted_temperature", probe.calibration.fitted_temperature
    )


def _default_sample_sizes(
    dataset: str,
    runs: Sequence[RunResult],
) -> tuple[int, ...]:
    if dataset == "pathmnist":
        return PATHMNIST_SWEEP_SAMPLE_SIZES
    if dataset == "cifar10":
        return CIFAR10_SWEEP_SAMPLE_SIZES
    return tuple(sorted({run.sample_size for run in runs}))


def _differing_dict_keys(left: dict[str, Any], right: dict[str, Any]) -> tuple[str, ...]:
    keys = sorted(set(left) | set(right))
    return tuple(key for key in keys if left.get(key) != right.get(key))


def _record_artifact(
    seen: dict[str, _SeenArtifact[_T]],
    *,
    kind: ArtifactKind,
    artifact_id: str,
    item: _T,
    payload: dict[str, Any],
    source: str,
    duplicate_identical: set[str],
    conflicts: list[MergeConflict],
) -> None:
    existing = seen.get(artifact_id)
    if existing is None:
        seen[artifact_id] = _SeenArtifact(item=item, payload=payload, source=source)
        return
    if existing.payload == payload:
        duplicate_identical.add(artifact_id)
        return
    conflicts.append(
        MergeConflict(
            artifact_kind=kind,
            artifact_id=artifact_id,
            source_a=existing.source,
            source_b=source,
            differing_fields=_differing_dict_keys(existing.payload, payload),
        )
    )


def _parse_run_record(artifact_id: str, source: str, payload: dict[str, Any]) -> RunResult:
    try:
        run = RunResult.from_dict(payload)
    except (TypeError, KeyError, ValueError) as exc:
        raise ValueError(f"invalid metrics JSON in {source}: {exc}") from exc
    if artifact_id != run.run_id:
        raise ValueError(
            f"metrics filename stem mismatch: {artifact_id!r} does not match "
            f"run_id {run.run_id!r}"
        )
    _validate_run_result_finite(run)
    return run


def _parse_probe_record(artifact_id: str, source: str, payload: dict[str, Any]) -> ProbeResult:
    try:
        probe = ProbeResult.from_dict(payload)
    except (TypeError, KeyError, ValueError) as exc:
        raise ValueError(f"invalid probe JSON in {source}: {exc}") from exc
    if artifact_id != probe.probe_id:
        raise ValueError(
            f"probe filename stem mismatch: {artifact_id!r} does not match "
            f"probe_id {probe.probe_id!r}"
        )
    _validate_probe_result_finite(probe)
    return probe


def merge_shard_outputs(
    shard_stores: Sequence[ArtifactStore],
    *,
    dataset: str,
    probe_stores: Sequence[ArtifactStore] | None = None,
    probe_target_split: ProbeTargetSplit = "test",
    probe_use_ema: bool = True,
    expected_arms: Sequence[str] | None = None,
    expected_sample_sizes: Sequence[int] | None = None,
    expected_seeds: Sequence[int] = DEFAULT_SWEEP_SEEDS,
) -> MergedShardDataset:
    """Merge lightweight Sweep JSON metrics and filtered Probes across Shard ArtifactStores."""
    if not shard_stores:
        raise ValueError("shard_stores must be non-empty")
    if not dataset:
        raise ValueError("dataset must be non-empty")
    if probe_target_split not in VALID_PROBE_TARGET_SPLITS:
        raise ValueError(
            f"probe_target_split must be 'val' or 'test', got {probe_target_split!r}"
        )
    arms = _validate_expected_arms(expected_arms)
    validated_sizes = _validate_expected_sample_sizes(expected_sample_sizes)
    norm_seeds = normalize_seeds(expected_seeds)

    seen_metrics_sources: set[str] = set()
    seen_runs: dict[str, _SeenArtifact[RunResult]] = {}
    duplicate_identical: set[str] = set()
    conflicts: list[MergeConflict] = []

    metrics_records = sorted(
        (record for store in shard_stores for record in store.list_metrics_records()),
        key=lambda rec: rec.source,
    )
    for record in metrics_records:
        if record.source in seen_metrics_sources:
            continue
        seen_metrics_sources.add(record.source)
        run = _parse_run_record(record.artifact_id, record.source, record.payload)
        if run.dataset != dataset or run.mode != "sweep":
            continue
        _record_artifact(
            seen_runs,
            kind="metrics",
            artifact_id=run.run_id,
            item=run,
            payload=run.to_dict(),
            source=record.source,
            duplicate_identical=duplicate_identical,
            conflicts=conflicts,
        )

    active_probe_stores = probe_stores if probe_stores is not None else shard_stores
    seen_probe_sources: set[str] = set()
    seen_probes: dict[str, _SeenArtifact[ProbeResult]] = {}
    seen_probe_keys: dict[_ProbeLogicalKey, _SeenArtifact[ProbeResult]] = {}

    probe_records = sorted(
        (record for store in active_probe_stores for record in store.list_probe_records()),
        key=lambda rec: rec.source,
    )
    for record in probe_records:
        if record.source in seen_probe_sources:
            continue
        seen_probe_sources.add(record.source)
        probe = _parse_probe_record(record.artifact_id, record.source, record.payload)
        if (
            probe.dataset != dataset
            or probe.target_split != probe_target_split
            or probe.use_ema != probe_use_ema
        ):
            continue
        probe_payload = probe.to_dict()
        _record_artifact(
            seen_probes,
            kind="probe",
            artifact_id=probe.probe_id,
            item=probe,
            payload=probe_payload,
            source=record.source,
            duplicate_identical=duplicate_identical,
            conflicts=conflicts,
        )
        logical_key = _ProbeLogicalKey(
            group=_ProbeGroupKey(
                dataset=probe.dataset,
                sample_size=probe.sample_size,
                seed=probe.seed,
                target_split=probe.target_split,
                use_ema=probe.use_ema,
            ),
            arm=probe.arm,
        )
        existing_by_key = seen_probe_keys.get(logical_key)
        if existing_by_key is None:
            seen_probe_keys[logical_key] = _SeenArtifact(
                item=probe,
                payload=probe_payload,
                source=record.source,
            )
        elif existing_by_key.item.probe_id != probe.probe_id:
            conflicts.append(
                MergeConflict(
                    artifact_kind="probe",
                    artifact_id=(
                        f"{probe.probe_id} (key conflict with {existing_by_key.item.probe_id})"
                    ),
                    source_a=existing_by_key.source,
                    source_b=record.source,
                    differing_fields=_differing_dict_keys(existing_by_key.payload, probe_payload),
                )
            )

    if conflicts:
        raise ShardMergeConflictError(conflicts)

    runs = tuple(
        sorted(
            (entry.item for entry in seen_runs.values()),
            key=lambda r: (r.sample_size, r.arm, r.seed, r.run_id),
        )
    )
    probes = tuple(
        sorted(
            (entry.item for entry in seen_probes.values()),
            key=lambda p: (p.sample_size, p.arm, p.seed, p.target_split, p.probe_id),
        )
    )

    sizes = (
        validated_sizes
        if validated_sizes is not None
        else _default_sample_sizes(dataset, runs)
    )
    expected_run_ids = tuple(
        sorted(
            format_run_id(dataset, arm, size, seed)
            for arm in arms
            for size in sizes
            for seed in norm_seeds
        )
    )
    expected_set = set(expected_run_ids)
    actual_set = {run.run_id for run in runs}
    missing_run_ids = tuple(sorted(expected_set - actual_set))
    unexpected_run_ids = tuple(sorted(actual_set - expected_set))

    return MergedShardDataset(
        dataset=dataset,
        runs=runs,
        probes=probes,
        expected_run_ids=expected_run_ids,
        missing_run_ids=missing_run_ids,
        unexpected_run_ids=unexpected_run_ids,
        duplicate_identical_ids=tuple(sorted(duplicate_identical)),
        conflicts=(),
    )


@dataclass(frozen=True)
class PairedConfidenceInterval:
    """Two-sided paired Student-t confidence interval in percentage points."""

    n_seeds: int
    seeds: tuple[int, ...]
    mean_diff_pp: float
    std_diff_pp: float
    se_diff_pp: float
    t_critical: float
    confidence_level: float
    ci_low_pp: float
    ci_high_pp: float
    per_seed_diffs_pp: tuple[float, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize this confidence interval to JSON-compatible primitives."""
        return {
            "n_seeds": self.n_seeds,
            "seeds": list(self.seeds),
            "mean_diff_pp": self.mean_diff_pp,
            "std_diff_pp": self.std_diff_pp,
            "se_diff_pp": self.se_diff_pp,
            "t_critical": self.t_critical,
            "confidence_level": self.confidence_level,
            "ci_low_pp": self.ci_low_pp,
            "ci_high_pp": self.ci_high_pp,
            "per_seed_diffs_pp": list(self.per_seed_diffs_pp),
        }


@dataclass(frozen=True)
class ClassDiscordance:
    """Per-class discordant image counts between two paired Arms."""

    true_label: int
    a_only_correct: int
    b_only_correct: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize per-class discordance counts to JSON-compatible primitives."""
        return {
            "true_label": self.true_label,
            "a_only_correct": self.a_only_correct,
            "b_only_correct": self.b_only_correct,
        }


@dataclass(frozen=True)
class McNemarResult:
    """Exact two-sided McNemar test outcome on paired per-image predictions."""

    arm_a: str
    arm_b: str
    total_images: int
    both_correct: int
    a_only_correct: int
    b_only_correct: int
    both_wrong: int
    discordant_pairs: int
    acc_a: float
    acc_b: float
    diff_pp: float
    exact_p_value: float
    per_class_discordance: tuple[ClassDiscordance, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize this McNemar result to JSON-compatible primitives."""
        return {
            "arm_a": self.arm_a,
            "arm_b": self.arm_b,
            "total_images": self.total_images,
            "both_correct": self.both_correct,
            "a_only_correct": self.a_only_correct,
            "b_only_correct": self.b_only_correct,
            "both_wrong": self.both_wrong,
            "discordant_pairs": self.discordant_pairs,
            "acc_a": self.acc_a,
            "acc_b": self.acc_b,
            "diff_pp": self.diff_pp,
            "exact_p_value": self.exact_p_value,
            "per_class_discordance": [entry.to_dict() for entry in self.per_class_discordance],
        }


def _betacf(a: float, b: float, x: float) -> float:
    """Evaluate the continued fraction for the regularized incomplete beta function."""
    fpmin = 1e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, 201):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-14:
            break
    return h


def _regularized_incomplete_beta(x: float, a: float, b: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _student_t_critical(df: int, confidence: float) -> float:
    if df < 1:
        raise ValueError(f"degrees of freedom must be >= 1, got {df}")
    _validate_confidence(confidence)
    target = 1.0 - confidence
    half_df = df / 2.0
    low = 0.0
    high = 1.0
    for _ in range(80):
        mid = 0.5 * (low + high)
        if _regularized_incomplete_beta(mid, half_df, 0.5) < target:
            low = mid
        else:
            high = mid
    x = 0.5 * (low + high)
    return math.sqrt(df * (1.0 - x) / x)


def compute_paired_ci(
    values_a: Sequence[float],
    values_b: Sequence[float],
    *,
    seeds: Sequence[int] | None = None,
    confidence: float = 0.95,
) -> PairedConfidenceInterval:
    """Compute a two-sided paired Student-t confidence interval for (values_a - values_b)."""
    if len(values_a) != len(values_b):
        raise ValueError(
            f"values_a and values_b must have matching length, got {len(values_a)} "
            f"and {len(values_b)}"
        )
    n = len(values_a)
    if n < 2:
        raise ValueError(f"paired confidence interval requires at least 2 seeds, got {n}")
    _validate_confidence(confidence)

    if seeds is None:
        resolved_seeds = tuple(range(n))
    else:
        if len(seeds) != n:
            raise ValueError(
                f"seeds must have matching length with values, got {len(seeds)} and {n}"
            )
        normalize_seeds(seeds)
        resolved_seeds = tuple(seeds)

    diffs: list[float] = []
    for idx, (val_a, val_b) in enumerate(zip(values_a, values_b, strict=True)):
        finite_a = require_finite(f"values_a[{idx}]", float(val_a))
        finite_b = require_finite(f"values_b[{idx}]", float(val_b))
        diffs.append(finite_a - finite_b)

    mean_diff = math.fsum(diffs) / float(n)
    var_diff = math.fsum((d - mean_diff) ** 2 for d in diffs) / float(n - 1)
    std_diff = math.sqrt(var_diff)
    se_diff = std_diff / math.sqrt(float(n))
    t_crit = _student_t_critical(n - 1, confidence)
    half_width = t_crit * se_diff
    return PairedConfidenceInterval(
        n_seeds=n,
        seeds=resolved_seeds,
        mean_diff_pp=mean_diff,
        std_diff_pp=std_diff,
        se_diff_pp=se_diff,
        t_critical=t_crit,
        confidence_level=confidence,
        ci_low_pp=mean_diff - half_width,
        ci_high_pp=mean_diff + half_width,
        per_seed_diffs_pp=tuple(diffs),
    )


def _exact_two_sided_binomial_p(k: int, n: int) -> float:
    if n == 0 or 2 * k >= n:
        return 1.0
    term = 1
    total = 1
    for i in range(1, k + 1):
        term = term * (n - i + 1) // i
        total += term
    numerator = 2 * total
    if n <= 1022:
        return min(1.0, numerator / (1 << n))
    shift = max(0, numerator.bit_length() - 60)
    return min(1.0, math.ldexp(float(numerator >> shift), shift - n))


def compute_mcnemar_test(
    predictions_a: Sequence[PerImagePrediction],
    predictions_b: Sequence[PerImagePrediction],
    *,
    arm_a: str = "arm_a",
    arm_b: str = "arm_b",
) -> McNemarResult:
    """Compute exact two-sided McNemar test on index-aligned PerImagePrediction sequences."""
    if not predictions_a or not predictions_b:
        raise ValueError("predictions_a and predictions_b must be non-empty")
    if len(predictions_a) != len(predictions_b):
        raise ValueError(
            f"predictions_a and predictions_b must have matching length, "
            f"got {len(predictions_a)} and {len(predictions_b)}"
        )

    map_a: dict[int, PerImagePrediction] = {}
    for row in predictions_a:
        if row.index in map_a:
            raise ValueError(f"predictions_a contains duplicate index {row.index}")
        map_a[row.index] = row

    map_b: dict[int, PerImagePrediction] = {}
    for row in predictions_b:
        if row.index in map_b:
            raise ValueError(f"predictions_b contains duplicate index {row.index}")
        map_b[row.index] = row

    if set(map_a) != set(map_b):
        raise ValueError("predictions_a and predictions_b must share identical sample indices")

    both_correct = 0
    a_only_correct = 0
    b_only_correct = 0
    both_wrong = 0
    class_a_only: dict[int, int] = defaultdict(int)
    class_b_only: dict[int, int] = defaultdict(int)
    seen_classes: set[int] = set()

    for idx in sorted(map_a):
        row_a = map_a[idx]
        row_b = map_b[idx]
        if row_a.true_label != row_b.true_label:
            raise ValueError(
                f"true_label mismatch at sample index {idx}: "
                f"{row_a.true_label} vs {row_b.true_label}"
            )
        seen_classes.add(row_a.true_label)
        correct_a = row_a.predicted_label == row_a.true_label
        correct_b = row_b.predicted_label == row_b.true_label
        if correct_a and correct_b:
            both_correct += 1
        elif correct_a:
            a_only_correct += 1
            class_a_only[row_a.true_label] += 1
        elif correct_b:
            b_only_correct += 1
            class_b_only[row_a.true_label] += 1
        else:
            both_wrong += 1

    total = len(map_a)
    discordant = a_only_correct + b_only_correct
    acc_a = (both_correct + a_only_correct) / float(total)
    acc_b = (both_correct + b_only_correct) / float(total)
    p_value = _exact_two_sided_binomial_p(min(a_only_correct, b_only_correct), discordant)
    per_class = tuple(
        ClassDiscordance(
            true_label=cls_id,
            a_only_correct=class_a_only[cls_id],
            b_only_correct=class_b_only[cls_id],
        )
        for cls_id in sorted(seen_classes)
    )
    return McNemarResult(
        arm_a=arm_a,
        arm_b=arm_b,
        total_images=total,
        both_correct=both_correct,
        a_only_correct=a_only_correct,
        b_only_correct=b_only_correct,
        both_wrong=both_wrong,
        discordant_pairs=discordant,
        acc_a=acc_a,
        acc_b=acc_b,
        diff_pp=100.0 * (acc_a - acc_b),
        exact_p_value=p_value,
        per_class_discordance=per_class,
    )


@dataclass(frozen=True)
class HypothesisVerdict:
    """Decision record for one pre-registered hypothesis."""

    hypothesis: HypothesisId
    statement: str
    verdict: Verdict
    comparisons: dict[str, PairedConfidenceInterval | None]
    summary: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize this hypothesis verdict to JSON-compatible primitives."""
        return {
            "hypothesis": self.hypothesis,
            "statement": self.statement,
            "verdict": self.verdict,
            "comparisons": {
                key: (interval.to_dict() if interval is not None else None)
                for key, interval in sorted(self.comparisons.items())
            },
            "summary": self.summary,
        }


def _resolve_scarce_and_full_sizes(
    dataset: str,
    runs: Sequence[RunResult],
    *,
    scarce_sample_size: int | None,
    full_sample_size: int | None,
) -> tuple[int | None, int | None]:
    _validate_sample_size_bounds(scarce_sample_size, full_sample_size)
    defaults = _default_sample_sizes(dataset, runs)
    default_scarce = defaults[0] if len(defaults) >= 1 else None
    default_full = defaults[-1] if len(defaults) >= 2 else None
    resolved_scarce = scarce_sample_size if scarce_sample_size is not None else default_scarce
    resolved_full = full_sample_size if full_sample_size is not None else default_full
    _validate_sample_size_bounds(resolved_scarce, resolved_full)
    return resolved_scarce, resolved_full


def _index_accuracy_pp(
    runs: Sequence[RunResult],
    *,
    metric: AccuracyMetric,
) -> dict[tuple[str, int], dict[int, float]]:
    if metric not in VALID_ACCURACY_METRICS:
        raise ValueError(f"unsupported metric: {metric!r}")
    indexed: dict[tuple[str, int], dict[int, float]] = {}
    for run in runs:
        raw_value = getattr(run, metric)
        if raw_value is None:
            raise ValueError(f"Run {run.run_id!r} has None for test metric {metric!r}")
        acc_pp = 100.0 * require_finite(f"{run.run_id}.{metric}", float(raw_value))
        bucket = indexed.setdefault((run.arm, run.sample_size), {})
        if run.seed in bucket:
            raise ValueError(
                f"duplicate (arm, sample_size, seed) entry for "
                f"({run.arm!r}, {run.sample_size}, {run.seed})"
            )
        bucket[run.seed] = acc_pp
    return indexed


def _paired_arm_ci(
    indexed: dict[tuple[str, int], dict[int, float]],
    *,
    arm_a: str,
    arm_b: str,
    sample_size: int | None,
    confidence: float,
) -> PairedConfidenceInterval | None:
    if sample_size is None:
        return None
    bucket_a = indexed.get((arm_a, sample_size), {})
    bucket_b = indexed.get((arm_b, sample_size), {})
    shared = sorted(set(bucket_a) & set(bucket_b))
    if len(shared) < 2:
        return None
    return compute_paired_ci(
        [bucket_a[seed] for seed in shared],
        [bucket_b[seed] for seed in shared],
        seeds=shared,
        confidence=confidence,
    )


def _format_ci_summary(label: str, interval: PairedConfidenceInterval | None) -> str:
    if interval is None:
        return f"{label}: fewer than 2 paired seeds"
    pct = int(round(interval.confidence_level * 100))
    return (
        f"{label}: mean {interval.mean_diff_pp:+.2f} pp "
        f"({pct}% CI [{interval.ci_low_pp:+.2f}, {interval.ci_high_pp:+.2f}], "
        f"n={interval.n_seeds} seeds)"
    )


def evaluate_hypotheses(
    runs: Sequence[RunResult],
    *,
    dataset: str,
    metric: AccuracyMetric = "ema_test_acc",
    scarce_sample_size: int | None = None,
    full_sample_size: int | None = None,
    h1_threshold_pp: float = 2.0,
    confidence: float = 0.95,
) -> dict[str, HypothesisVerdict]:
    """Evaluate pre-registered hypotheses H1, H2, and H3 from paired multi-seed Sweep Runs."""
    require_finite("h1_threshold_pp", h1_threshold_pp)
    _validate_confidence(confidence)
    scarce_n, full_n = _resolve_scarce_and_full_sizes(
        dataset,
        runs,
        scarce_sample_size=scarce_sample_size,
        full_sample_size=full_sample_size,
    )
    indexed = _index_accuracy_pp(runs, metric=metric)

    h1_ci: PairedConfidenceInterval | None = None
    if scarce_n is not None and full_n is not None:
        looped_scarce = indexed.get(("Looped", scarce_n), {})
        distinct_scarce = indexed.get(("Distinct", scarce_n), {})
        looped_full = indexed.get(("Looped", full_n), {})
        distinct_full = indexed.get(("Distinct", full_n), {})
        shared_h1 = sorted(
            set(looped_scarce) & set(distinct_scarce) & set(looped_full) & set(distinct_full)
        )
        if len(shared_h1) >= 2:
            delta_scarce = [looped_scarce[s] - distinct_scarce[s] for s in shared_h1]
            delta_full = [looped_full[s] - distinct_full[s] for s in shared_h1]
            h1_ci = compute_paired_ci(
                delta_scarce,
                delta_full,
                seeds=shared_h1,
                confidence=confidence,
            )

    if h1_ci is None:
        h1_verdict: Verdict = "inconclusive"
    elif h1_ci.ci_low_pp >= h1_threshold_pp:
        h1_verdict = "confirmed"
    elif h1_ci.ci_high_pp < h1_threshold_pp:
        h1_verdict = "refuted"
    else:
        h1_verdict = "inconclusive"

    h1_statement = (
        f"Delta({scarce_n}) - Delta({full_n}) >= {h1_threshold_pp:.2f} pp"
        if scarce_n is not None and full_n is not None
        else f"Delta(scarce) - Delta(full) >= {h1_threshold_pp:.2f} pp"
    )
    h1_record = HypothesisVerdict(
        hypothesis="H1",
        statement=h1_statement,
        verdict=h1_verdict,
        comparisons={"delta_scarce_minus_full": h1_ci},
        summary=_format_ci_summary("Delta(scarce) - Delta(full)", h1_ci),
    )

    h2_ci = _paired_arm_ci(
        indexed,
        arm_a="Looped",
        arm_b="Distinct",
        sample_size=full_n,
        confidence=confidence,
    )
    if h2_ci is None:
        h2_verdict: Verdict = "inconclusive"
    elif h2_ci.ci_high_pp < 0.0:
        h2_verdict = "confirmed"
    elif h2_ci.ci_low_pp >= 0.0:
        h2_verdict = "refuted"
    else:
        h2_verdict = "inconclusive"

    h2_statement = (
        f"Delta({full_n}) < 0.00 pp (Distinct beats Looped at full Sample Size)"
        if full_n is not None
        else "Delta(full) < 0.00 pp (Distinct beats Looped at full Sample Size)"
    )
    h2_record = HypothesisVerdict(
        hypothesis="H2",
        statement=h2_statement,
        verdict=h2_verdict,
        comparisons={"looped_minus_distinct_full": h2_ci},
        summary=_format_ci_summary("Looped - Distinct (full)", h2_ci),
    )

    h3_narrow_ci = _paired_arm_ci(
        indexed,
        arm_a="Looped",
        arm_b="Narrow",
        sample_size=scarce_n,
        confidence=confidence,
    )
    h3_short_ci = _paired_arm_ci(
        indexed,
        arm_a="Looped",
        arm_b="Short",
        sample_size=scarce_n,
        confidence=confidence,
    )
    if (
        h3_narrow_ci is not None
        and h3_short_ci is not None
        and h3_narrow_ci.ci_low_pp > 0.0
        and h3_short_ci.ci_low_pp > 0.0
    ):
        h3_verdict: Verdict = "confirmed"
    elif (h3_narrow_ci is not None and h3_narrow_ci.ci_high_pp <= 0.0) or (
        h3_short_ci is not None and h3_short_ci.ci_high_pp <= 0.0
    ):
        h3_verdict = "refuted"
    else:
        h3_verdict = "inconclusive"

    h3_statement = (
        f"At N={scarce_n}, Looped beats both Narrow and Short (paired CIs > 0)"
        if scarce_n is not None
        else "At scarce N, Looped beats both Narrow and Short (paired CIs > 0)"
    )
    h3_summary = "; ".join(
        (
            _format_ci_summary("Looped - Narrow (scarce)", h3_narrow_ci),
            _format_ci_summary("Looped - Short (scarce)", h3_short_ci),
        )
    )
    h3_record = HypothesisVerdict(
        hypothesis="H3",
        statement=h3_statement,
        verdict=h3_verdict,
        comparisons={
            "looped_minus_narrow_scarce": h3_narrow_ci,
            "looped_minus_short_scarce": h3_short_ci,
        },
        summary=h3_summary,
    )

    return {"H1": h1_record, "H2": h2_record, "H3": h3_record}


@dataclass(frozen=True)
class PairedMcNemarComparison:
    """Paired McNemar result tagged with dataset, Sample Size, seed, split, and weight source."""

    dataset: str
    sample_size: int
    seed: int
    target_split: ProbeTargetSplit
    use_ema: bool
    result: McNemarResult

    @property
    def arm_a(self) -> str:
        """First Arm name in this paired comparison."""
        return self.result.arm_a

    @property
    def arm_b(self) -> str:
        """Second Arm name in this paired comparison."""
        return self.result.arm_b

    def to_dict(self) -> dict[str, Any]:
        """Serialize this tagged McNemar comparison to JSON-compatible primitives."""
        return {
            "dataset": self.dataset,
            "sample_size": self.sample_size,
            "seed": self.seed,
            "target_split": self.target_split,
            "use_ema": self.use_ema,
            "result": self.result.to_dict(),
        }


@dataclass(frozen=True)
class ArmSampleSummary:
    """Aggregated metrics across seeds for one (Arm, Sample Size) cell."""

    arm: str
    sample_size: int
    n_seeds: int
    seeds: tuple[int, ...]
    param_count: int
    flops_per_image: int
    mean_acc_pp: float
    std_acc_pp: float | None
    ci_low_pp: float | None
    ci_high_pp: float | None
    delta_vs_distinct: PairedConfidenceInterval | None
    mean_loss: float
    mean_wall_seconds: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize this Arm/Sample Size summary to JSON-compatible primitives."""
        return {
            "arm": self.arm,
            "sample_size": self.sample_size,
            "n_seeds": self.n_seeds,
            "seeds": list(self.seeds),
            "param_count": self.param_count,
            "flops_per_image": self.flops_per_image,
            "mean_acc_pp": self.mean_acc_pp,
            "std_acc_pp": self.std_acc_pp,
            "ci_low_pp": self.ci_low_pp,
            "ci_high_pp": self.ci_high_pp,
            "delta_vs_distinct": (
                self.delta_vs_distinct.to_dict() if self.delta_vs_distinct is not None else None
            ),
            "mean_loss": self.mean_loss,
            "mean_wall_seconds": self.mean_wall_seconds,
        }


@dataclass(frozen=True)
class AnalysisConfig:
    """Configuration for merging Sweep Shard outputs and generating analysis artifacts."""

    dataset: str
    metric: AccuracyMetric = "ema_test_acc"
    probe_target_split: ProbeTargetSplit = "test"
    probe_use_ema: bool | None = None
    expected_arms: tuple[str, ...] | None = None
    expected_sample_sizes: tuple[int, ...] | None = None
    expected_seeds: tuple[int, ...] = DEFAULT_SWEEP_SEEDS
    scarce_sample_size: int | None = None
    full_sample_size: int | None = None
    h1_threshold_pp: float = 2.0
    confidence_level: float = 0.95

    def __post_init__(self) -> None:
        if not self.dataset:
            raise ValueError("dataset must be non-empty")
        if self.metric not in VALID_ACCURACY_METRICS:
            raise ValueError(f"unsupported metric: {self.metric!r}")
        if self.probe_target_split not in VALID_PROBE_TARGET_SPLITS:
            raise ValueError(
                f"probe_target_split must be 'val' or 'test', got {self.probe_target_split!r}"
            )
        if self.expected_arms is not None:
            _validate_expected_arms(self.expected_arms)
        if self.expected_sample_sizes is not None:
            _validate_expected_sample_sizes(self.expected_sample_sizes)
        normalize_seeds(self.expected_seeds)
        _validate_sample_size_bounds(self.scarce_sample_size, self.full_sample_size)
        require_finite("h1_threshold_pp", self.h1_threshold_pp)
        _validate_confidence(self.confidence_level, name="confidence_level")

    @property
    def effective_probe_use_ema(self) -> bool:
        """Filter Probes to EMA weights when using EMA test accuracy unless overridden."""
        if self.probe_use_ema is not None:
            return self.probe_use_ema
        return self.metric == "ema_test_acc"


@dataclass(frozen=True)
class AnalysisReport:
    """Complete output of merging Shards, running statistical tests, and persisting outputs."""

    dataset: str
    metric: AccuracyMetric
    probe_target_split: ProbeTargetSplit
    probe_use_ema: bool
    confidence_level: float
    merged: MergedShardDataset
    arm_summaries: tuple[ArmSampleSummary, ...]
    hypotheses: dict[str, HypothesisVerdict]
    mcnemar_results: tuple[PairedMcNemarComparison, ...]
    generated_files: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        """Serialize this analysis report to lightweight JSON-compatible primitives."""
        return {
            "dataset": self.dataset,
            "metric": self.metric,
            "probe_target_split": self.probe_target_split,
            "probe_use_ema": self.probe_use_ema,
            "confidence_level": self.confidence_level,
            "merged": self.merged.to_dict(),
            "arm_summaries": [row.to_dict() for row in self.arm_summaries],
            "hypotheses": {
                key: verdict.to_dict() for key, verdict in sorted(self.hypotheses.items())
            },
            "mcnemar_results": [item.to_dict() for item in self.mcnemar_results],
            "generated_files": dict(sorted(self.generated_files.items())),
        }


def _loss_metric_for(metric: AccuracyMetric) -> str:
    return "ema_test_loss" if metric == "ema_test_acc" else "test_loss"


def _build_arm_summaries(
    runs: Sequence[RunResult],
    *,
    metric: AccuracyMetric,
    confidence: float,
) -> tuple[ArmSampleSummary, ...]:
    indexed = _index_accuracy_pp(runs, metric=metric)
    loss_field = _loss_metric_for(metric)
    grouped: dict[tuple[str, int], list[RunResult]] = {}
    for run in runs:
        grouped.setdefault((run.arm, run.sample_size), []).append(run)

    summaries: list[ArmSampleSummary] = []
    for (arm, sample_size), group in sorted(
        grouped.items(),
        key=lambda item: (item[0][1], item[0][0]),
    ):
        group_sorted = sorted(group, key=lambda r: r.seed)
        seeds = tuple(r.seed for r in group_sorted)
        accs = [100.0 * float(getattr(r, metric)) for r in group_sorted]
        losses = [float(getattr(r, loss_field)) for r in group_sorted]
        walls = [r.wall_seconds for r in group_sorted]
        n = len(accs)
        mean_acc = math.fsum(accs) / float(n)
        if n >= 2:
            var_acc = math.fsum((a - mean_acc) ** 2 for a in accs) / float(n - 1)
            computed_std = math.sqrt(var_acc)
            half = _student_t_critical(n - 1, confidence) * (computed_std / math.sqrt(float(n)))
            std_acc: float | None = computed_std
            ci_low: float | None = mean_acc - half
            ci_high: float | None = mean_acc + half
        else:
            std_acc = None
            ci_low = None
            ci_high = None

        delta_vs_distinct = (
            _paired_arm_ci(
                indexed,
                arm_a=arm,
                arm_b="Distinct",
                sample_size=sample_size,
                confidence=confidence,
            )
            if arm != "Distinct"
            else None
        )
        summaries.append(
            ArmSampleSummary(
                arm=arm,
                sample_size=sample_size,
                n_seeds=n,
                seeds=seeds,
                param_count=group_sorted[0].param_count,
                flops_per_image=group_sorted[0].flops_per_image,
                mean_acc_pp=mean_acc,
                std_acc_pp=std_acc,
                ci_low_pp=ci_low,
                ci_high_pp=ci_high,
                delta_vs_distinct=delta_vs_distinct,
                mean_loss=math.fsum(losses) / float(n),
                mean_wall_seconds=math.fsum(walls) / float(n),
            )
        )
    return tuple(summaries)


def _select_mcnemar_pairs(by_arm: dict[str, ProbeResult]) -> list[tuple[str, str]]:
    standard = [
        (arm_a, arm_b)
        for arm_a, arm_b in _STANDARD_MCNEMAR_PAIRS
        if arm_a in by_arm and arm_b in by_arm
    ]
    if standard:
        return standard
    first, second = sorted(by_arm)[:2]
    return [(first, second)]


def _build_mcnemar_comparisons(
    probes: Sequence[ProbeResult],
) -> tuple[PairedMcNemarComparison, ...]:
    grouped: dict[_ProbeGroupKey, dict[str, ProbeResult]] = {}
    for probe in probes:
        if not probe.predictions:
            continue
        key = _ProbeGroupKey(
            dataset=probe.dataset,
            sample_size=probe.sample_size,
            seed=probe.seed,
            target_split=probe.target_split,
            use_ema=probe.use_ema,
        )
        grouped.setdefault(key, {})[probe.arm] = probe

    comparisons: list[PairedMcNemarComparison] = []
    sorted_keys = sorted(
        grouped,
        key=lambda k: (k.dataset, k.sample_size, k.seed, k.target_split, not k.use_ema),
    )
    for key in sorted_keys:
        by_arm = grouped[key]
        if len(by_arm) < 2:
            continue
        for arm_a, arm_b in _select_mcnemar_pairs(by_arm):
            result = compute_mcnemar_test(
                by_arm[arm_a].predictions,
                by_arm[arm_b].predictions,
                arm_a=arm_a,
                arm_b=arm_b,
            )
            comparisons.append(
                PairedMcNemarComparison(
                    dataset=key.dataset,
                    sample_size=key.sample_size,
                    seed=key.seed,
                    target_split=key.target_split,
                    use_ema=key.use_ema,
                    result=result,
                )
            )
    return tuple(comparisons)


def run_analysis(
    shard_stores: Sequence[ArtifactStore],
    output_store: ArtifactStore,
    config: AnalysisConfig,
    *,
    probe_stores: Sequence[ArtifactStore] | None = None,
    render_figures: bool = True,
) -> AnalysisReport:
    """Merge Sweep Shard stores, evaluate hypotheses and McNemar tests, and persist artifacts."""
    from looped_convnext.figures import render_analysis_figures
    from looped_convnext.reporting import format_analysis_tables

    probe_use_ema = config.effective_probe_use_ema
    merged = merge_shard_outputs(
        shard_stores,
        dataset=config.dataset,
        probe_stores=probe_stores,
        probe_target_split=config.probe_target_split,
        probe_use_ema=probe_use_ema,
        expected_arms=config.expected_arms,
        expected_sample_sizes=config.expected_sample_sizes,
        expected_seeds=config.expected_seeds,
    )
    arm_summaries = _build_arm_summaries(
        merged.runs,
        metric=config.metric,
        confidence=config.confidence_level,
    )
    hypotheses = evaluate_hypotheses(
        merged.runs,
        dataset=config.dataset,
        metric=config.metric,
        scarce_sample_size=config.scarce_sample_size,
        full_sample_size=config.full_sample_size,
        h1_threshold_pp=config.h1_threshold_pp,
        confidence=config.confidence_level,
    )
    mcnemar_results = _build_mcnemar_comparisons(merged.probes)

    core_report = AnalysisReport(
        dataset=config.dataset,
        metric=config.metric,
        probe_target_split=config.probe_target_split,
        probe_use_ema=probe_use_ema,
        confidence_level=config.confidence_level,
        merged=merged,
        arm_summaries=arm_summaries,
        hypotheses=hypotheses,
        mcnemar_results=mcnemar_results,
        generated_files={},
    )

    artifacts: dict[str, bytes] = dict(format_analysis_tables(core_report))
    if render_figures:
        artifacts.update(render_analysis_figures(core_report))

    generated: dict[str, str] = {}
    for filename in sorted(artifacts):
        generated[filename] = output_store.save_analysis_file(filename, artifacts[filename])

    summary_name = "analysis_summary.json"
    summary_placeholder = replace(core_report, generated_files=dict(generated))
    placeholder_bytes = (
        json.dumps(summary_placeholder.to_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")
    summary_location = output_store.save_analysis_file(summary_name, placeholder_bytes)
    generated[summary_name] = summary_location

    final_report = replace(core_report, generated_files=generated)
    final_bytes = (
        json.dumps(final_report.to_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")
    output_store.save_analysis_file(summary_name, final_bytes)
    return final_report
