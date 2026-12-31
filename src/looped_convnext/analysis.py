"""Shard result merging, paired statistical tests, and H1/H2/H3 hypothesis evaluation."""

from __future__ import annotations

import json
import math
import os
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

from looped_convnext.probes import PerImagePrediction, ProbeResult, ProbeTargetSplit
from looped_convnext.shard_runner import (
    CIFAR10_SWEEP_SAMPLE_SIZES,
    DEFAULT_SWEEP_ARMS,
    PATHMNIST_SWEEP_SAMPLE_SIZES,
)
from looped_convnext.types import (
    VALID_RUN_MODES,
    RunMode,
    RunResult,
    normalize_seeds,
    require_finite,
)

Verdict = Literal["confirmed", "refuted", "inconclusive"]
AccuracyMetric = Literal["ema_test_acc", "test_acc", "ema_val_acc", "val_acc"]
ArtifactKind = Literal["metrics", "probe"]

VALID_ACCURACY_METRICS: tuple[AccuracyMetric, ...] = (
    "ema_test_acc",
    "test_acc",
    "ema_val_acc",
    "val_acc",
)
DEFAULT_SWEEP_SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)


def _write_bytes_atomic(path: Path, data: bytes) -> None:
    """Write bytes to path via temp file, fsync, and atomic replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Serialize payload as deterministic finite JSON and write atomically."""
    encoded = (json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n").encode(
        "utf-8"
    )
    _write_bytes_atomic(path, encoded)


def _reject_nonfinite_json_constant(token: str) -> Any:
    raise ValueError(f"non-finite JSON constant is not allowed: {token!r}")


def _read_json_object(path: Path, *, label: str) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle, parse_constant=_reject_nonfinite_json_constant)
    if not isinstance(data, dict):
        raise ValueError(f"{label} must contain a JSON object")
    return cast(dict[str, Any], data)


@dataclass(frozen=True)
class MergeConflict:
    """Conflicting duplicate JSON artifact detected across Shard directories."""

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
    """Raised when merging Shards encounters conflicting duplicate artifact IDs."""

    def __init__(self, conflicts: Sequence[MergeConflict]) -> None:
        self.conflicts: tuple[MergeConflict, ...] = tuple(conflicts)
        ids = ", ".join(f"{c.artifact_kind}:{c.artifact_id}" for c in self.conflicts)
        super().__init__(f"conflicting duplicate artifacts found while merging Shards: {ids}")


@dataclass(frozen=True)
class MergedShardDataset:
    """Deterministic merged collection of Run metrics and Probe outputs across Shards."""

    dataset: str
    mode: RunMode
    runs: tuple[RunResult, ...]
    probes: tuple[ProbeResult, ...]
    expected_run_ids: tuple[str, ...]
    missing_run_ids: tuple[str, ...]
    unexpected_run_ids: tuple[str, ...]
    duplicate_identical_ids: tuple[str, ...]
    conflicts: tuple[MergeConflict, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize this merged dataset to JSON-compatible primitives."""
        return {
            "dataset": self.dataset,
            "mode": self.mode,
            "runs": [run.to_dict() for run in self.runs],
            "probes": [probe.to_dict() for probe in self.probes],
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


def _is_visible_json(path: Path, root: Path) -> bool:
    if not path.is_file() or path.suffix != ".json" or path.name.startswith("."):
        return False
    rel_parts = path.relative_to(root).parts
    return not any(part.startswith(".") for part in rel_parts)


def _collect_artifact_files(
    dirs: Sequence[Path],
    *,
    subdir_name: str,
    allow_direct_json: bool = False,
) -> list[Path]:
    resolved_dirs = sorted({Path(directory).resolve() for directory in dirs})
    for directory in resolved_dirs:
        if not directory.is_dir():
            raise FileNotFoundError(f"artifact directory does not exist: {directory}")

    collected: list[Path] = []
    for root in resolved_dirs:
        direct_sub = root / subdir_name
        if direct_sub.is_dir():
            candidates = sorted(direct_sub.glob("*.json"))
        else:
            candidates = sorted(root.rglob(f"{subdir_name}/*.json"))
            if allow_direct_json:
                direct_json = sorted(root.glob("*.json"))
                candidates = sorted(set(candidates) | set(direct_json))
        collected.extend(path for path in candidates if _is_visible_json(path, root))
    return sorted(collected)


def _default_sample_sizes(
    dataset: str,
    runs: Sequence[RunResult],
) -> tuple[int, ...]:
    if dataset == "pathmnist":
        return PATHMNIST_SWEEP_SAMPLE_SIZES
    if dataset == "cifar10":
        return CIFAR10_SWEEP_SAMPLE_SIZES
    discovered = sorted({run.sample_size for run in runs})
    return tuple(discovered)


def _differing_dict_keys(left: dict[str, Any], right: dict[str, Any]) -> tuple[str, ...]:
    keys = sorted(set(left) | set(right))
    return tuple(key for key in keys if left.get(key) != right.get(key))


def _record_artifact(
    seen: dict[str, tuple[Any, dict[str, Any], str]],
    *,
    kind: ArtifactKind,
    artifact_id: str,
    item: Any,
    payload: dict[str, Any],
    source: Path,
    duplicate_identical: set[str],
    conflicts: list[MergeConflict],
) -> None:
    if artifact_id not in seen:
        seen[artifact_id] = (item, payload, str(source))
        return
    _, existing_payload, existing_source = seen[artifact_id]
    if existing_payload == payload:
        duplicate_identical.add(artifact_id)
        return
    conflicts.append(
        MergeConflict(
            artifact_kind=kind,
            artifact_id=artifact_id,
            source_a=existing_source,
            source_b=str(source),
            differing_fields=_differing_dict_keys(existing_payload, payload),
        )
    )


def merge_shard_outputs(
    shard_dirs: Sequence[Path],
    *,
    dataset: str,
    mode: RunMode = "sweep",
    probe_dirs: Sequence[Path] | None = None,
    expected_arms: Sequence[str] | None = None,
    expected_sample_sizes: Sequence[int] | None = None,
    expected_seeds: Sequence[int] = DEFAULT_SWEEP_SEEDS,
    raise_on_conflict: bool = True,
) -> MergedShardDataset:
    """Merge lightweight JSON metrics and Probe outputs across disjoint Shard directories."""
    if not shard_dirs:
        raise ValueError("shard_dirs must be non-empty")
    if not dataset:
        raise ValueError("dataset must be non-empty")
    if mode not in VALID_RUN_MODES:
        raise ValueError(f"mode must be 'pilot' or 'sweep', got {mode!r}")
    norm_seeds = normalize_seeds(expected_seeds)

    seen_runs: dict[str, tuple[RunResult, dict[str, Any], str]] = {}
    seen_probes: dict[str, tuple[ProbeResult, dict[str, Any], str]] = {}
    duplicate_identical: set[str] = set()
    conflicts: list[MergeConflict] = []

    metrics_files = _collect_artifact_files(shard_dirs, subdir_name="metrics")
    for path in metrics_files:
        raw = _read_json_object(path, label=f"metrics file {path}")
        run = RunResult.from_dict(raw)
        if path.stem != run.run_id:
            raise ValueError(
                f"metrics filename stem mismatch: {path.name!r} does not match "
                f"run_id {run.run_id!r}"
            )
        _validate_run_result_finite(run)
        if run.dataset != dataset or run.mode != mode:
            continue
        _record_artifact(
            seen_runs,
            kind="metrics",
            artifact_id=run.run_id,
            item=run,
            payload=run.to_dict(),
            source=path,
            duplicate_identical=duplicate_identical,
            conflicts=conflicts,
        )

    probe_roots = probe_dirs if probe_dirs is not None else shard_dirs
    probe_files = _collect_artifact_files(
        probe_roots,
        subdir_name="probes",
        allow_direct_json=probe_dirs is not None,
    )
    for path in probe_files:
        raw = _read_json_object(path, label=f"probe file {path}")
        probe = ProbeResult.from_dict(raw)
        if path.stem != probe.probe_id:
            raise ValueError(
                f"probe filename stem mismatch: {path.name!r} does not match "
                f"probe_id {probe.probe_id!r}"
            )
        _validate_probe_result_finite(probe)
        if probe.dataset != dataset:
            continue
        _record_artifact(
            seen_probes,
            kind="probe",
            artifact_id=probe.probe_id,
            item=probe,
            payload=probe.to_dict(),
            source=path,
            duplicate_identical=duplicate_identical,
            conflicts=conflicts,
        )

    if raise_on_conflict and conflicts:
        raise ShardMergeConflictError(conflicts)

    runs = tuple(
        sorted(
            (entry[0] for entry in seen_runs.values()),
            key=lambda r: (r.sample_size, r.arm, r.seed, r.run_id),
        )
    )
    probes = tuple(
        sorted(
            (entry[0] for entry in seen_probes.values()),
            key=lambda p: (
                p.sample_size,
                p.arm,
                p.seed,
                p.target_split,
                p.probe_id,
            ),
        )
    )

    arms = tuple(expected_arms) if expected_arms is not None else DEFAULT_SWEEP_ARMS
    if not arms:
        raise ValueError("expected_arms must be non-empty")
    sizes = (
        tuple(sorted(set(expected_sample_sizes)))
        if expected_sample_sizes is not None
        else _default_sample_sizes(dataset, runs)
    )
    if any(size <= 0 for size in sizes):
        raise ValueError(f"expected_sample_sizes must be positive, got {sizes!r}")

    expected_run_ids = tuple(
        sorted(
            f"{dataset}__{arm}__n{size}__s{seed}"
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
        mode=mode,
        runs=runs,
        probes=probes,
        expected_run_ids=expected_run_ids,
        missing_run_ids=missing_run_ids,
        unexpected_run_ids=unexpected_run_ids,
        duplicate_identical_ids=tuple(sorted(duplicate_identical)),
        conflicts=tuple(conflicts),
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
class McNemarResult:
    """Exact two-sided McNemar test outcome on paired per-image predictions."""

    model_a: str
    model_b: str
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

    def to_dict(self) -> dict[str, Any]:
        """Serialize this McNemar result to JSON-compatible primitives."""
        return {
            "model_a": self.model_a,
            "model_b": self.model_b,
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
    if not math.isfinite(confidence) or not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be strictly in (0, 1), got {confidence!r}")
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
    if not math.isfinite(confidence) or not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be strictly in (0, 1), got {confidence!r}")

    if seeds is None:
        resolved_seeds = tuple(range(n))
    else:
        if len(seeds) != n:
            raise ValueError(
                f"seeds must have matching length with values, got {len(seeds)} and {n}"
            )
        resolved_seeds = normalize_seeds(seeds)
        if tuple(seeds) != resolved_seeds:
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
    model_a: str = "model_a",
    model_b: str = "model_b",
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

    for idx in sorted(map_a):
        row_a = map_a[idx]
        row_b = map_b[idx]
        if row_a.true_label != row_b.true_label:
            raise ValueError(
                f"true_label mismatch at sample index {idx}: "
                f"{row_a.true_label} vs {row_b.true_label}"
            )
        correct_a = row_a.predicted_label == row_a.true_label
        correct_b = row_b.predicted_label == row_b.true_label
        if correct_a and correct_b:
            both_correct += 1
        elif correct_a:
            a_only_correct += 1
        elif correct_b:
            b_only_correct += 1
        else:
            both_wrong += 1

    total = len(map_a)
    discordant = a_only_correct + b_only_correct
    acc_a = (both_correct + a_only_correct) / float(total)
    acc_b = (both_correct + b_only_correct) / float(total)
    p_value = _exact_two_sided_binomial_p(min(a_only_correct, b_only_correct), discordant)
    return McNemarResult(
        model_a=model_a,
        model_b=model_b,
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
    )


HypothesisId = Literal["H1", "H2", "H3"]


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
    if scarce_sample_size is not None and scarce_sample_size <= 0:
        raise ValueError(f"scarce_sample_size must be positive, got {scarce_sample_size}")
    if full_sample_size is not None and full_sample_size <= 0:
        raise ValueError(f"full_sample_size must be positive, got {full_sample_size}")

    resolved_scarce = scarce_sample_size
    resolved_full = full_sample_size
    if resolved_scarce is None and resolved_full is None:
        if dataset == "pathmnist":
            resolved_scarce, resolved_full = 450, 89996
        elif dataset == "cifar10":
            resolved_scarce, resolved_full = 500, 45000
        else:
            sizes = sorted({run.sample_size for run in runs})
            if len(sizes) >= 2:
                resolved_scarce, resolved_full = sizes[0], sizes[-1]
            elif len(sizes) == 1:
                resolved_scarce = sizes[0]
    elif resolved_scarce is None:
        sizes = sorted({run.sample_size for run in runs})
        if sizes and resolved_full is not None and sizes[0] < resolved_full:
            resolved_scarce = sizes[0]
    elif resolved_full is None:
        sizes = sorted({run.sample_size for run in runs})
        if sizes and sizes[-1] > resolved_scarce:
            resolved_full = sizes[-1]

    if (
        resolved_scarce is not None
        and resolved_full is not None
        and resolved_scarce >= resolved_full
    ):
        raise ValueError(
            f"scarce_sample_size ({resolved_scarce}) must be smaller than "
            f"full_sample_size ({resolved_full})"
        )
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
            raise ValueError(
                f"Run {run.run_id!r} has None for metric {metric!r}; "
                "use a validation metric for Pilot Runs"
            )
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
    """Evaluate pre-registered hypotheses H1, H2, and H3 from paired multi-seed Runs."""
    require_finite("h1_threshold_pp", h1_threshold_pp)
    if not math.isfinite(confidence) or not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be strictly in (0, 1), got {confidence!r}")
    scarce_n, full_n = _resolve_scarce_and_full_sizes(
        dataset,
        runs,
        scarce_sample_size=scarce_sample_size,
        full_sample_size=full_sample_size,
    )
    indexed = _index_accuracy_pp(runs, metric=metric)

    # H1: Delta(scarce_n) - Delta(full_n) >= h1_threshold_pp
    h1_ci: PairedConfidenceInterval | None = None
    if scarce_n is not None and full_n is not None:
        ls = indexed.get(("Looped", scarce_n), {})
        ds = indexed.get(("Distinct", scarce_n), {})
        lf = indexed.get(("Looped", full_n), {})
        df_map = indexed.get(("Distinct", full_n), {})
        shared_h1 = sorted(set(ls) & set(ds) & set(lf) & set(df_map))
        if len(shared_h1) >= 2:
            delta_scarce = [ls[s] - ds[s] for s in shared_h1]
            delta_full = [lf[s] - df_map[s] for s in shared_h1]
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

    # H2: Delta(full_n) < 0.0 pp (Distinct beats Looped at full Sample Size)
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
        f"Delta({full_n}) < 0.00 pp (Distinct beats Looped at full data)"
        if full_n is not None
        else "Delta(full) < 0.00 pp (Distinct beats Looped at full data)"
    )
    h2_record = HypothesisVerdict(
        hypothesis="H2",
        statement=h2_statement,
        verdict=h2_verdict,
        comparisons={"looped_minus_distinct_full": h2_ci},
        summary=_format_ci_summary("Looped - Distinct (full)", h2_ci),
    )

    # H3: At scarce_n, Looped beats both Narrow and Short (paired CIs > 0)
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


_STANDARD_MCNEMAR_PAIRS: tuple[tuple[str, str], ...] = (
    ("Looped", "Distinct"),
    ("Looped", "Narrow"),
    ("Looped", "Short"),
    ("Looped-SpatialUntied", "Looped"),
)


@dataclass(frozen=True)
class PairedMcNemarComparison:
    """Paired McNemar result tagged with dataset, Sample Size, seed, and split."""

    dataset: str
    sample_size: int
    seed: int
    target_split: ProbeTargetSplit
    use_ema: bool
    arm_a: str
    arm_b: str
    result: McNemarResult

    def to_dict(self) -> dict[str, Any]:
        """Serialize this tagged McNemar comparison to JSON-compatible primitives."""
        return {
            "dataset": self.dataset,
            "sample_size": self.sample_size,
            "seed": self.seed,
            "target_split": self.target_split,
            "use_ema": self.use_ema,
            "arm_a": self.arm_a,
            "arm_b": self.arm_b,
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
    """Configuration for merging Shard outputs and generating analysis artifacts."""

    dataset: str
    mode: RunMode = "sweep"
    metric: AccuracyMetric | None = None
    expected_arms: tuple[str, ...] | None = None
    expected_sample_sizes: tuple[int, ...] | None = None
    expected_seeds: tuple[int, ...] = DEFAULT_SWEEP_SEEDS
    scarce_sample_size: int | None = None
    full_sample_size: int | None = None
    h1_threshold_pp: float = 2.0
    confidence_level: float = 0.95
    allow_conflicts: bool = False

    def __post_init__(self) -> None:
        if not self.dataset:
            raise ValueError("dataset must be non-empty")
        if self.mode not in VALID_RUN_MODES:
            raise ValueError(f"mode must be 'pilot' or 'sweep', got {self.mode!r}")
        if self.metric is not None and self.metric not in VALID_ACCURACY_METRICS:
            raise ValueError(f"unsupported metric: {self.metric!r}")
        if self.expected_arms is not None and not self.expected_arms:
            raise ValueError("expected_arms must be non-empty when supplied")
        if self.expected_sample_sizes is not None:
            if not self.expected_sample_sizes:
                raise ValueError("expected_sample_sizes must be non-empty when supplied")
            if any(size <= 0 for size in self.expected_sample_sizes):
                raise ValueError(
                    f"expected_sample_sizes must be positive, got {self.expected_sample_sizes!r}"
                )
        normalize_seeds(self.expected_seeds)
        if self.scarce_sample_size is not None and self.scarce_sample_size <= 0:
            raise ValueError(f"scarce_sample_size must be positive, got {self.scarce_sample_size}")
        if self.full_sample_size is not None and self.full_sample_size <= 0:
            raise ValueError(f"full_sample_size must be positive, got {self.full_sample_size}")
        if (
            self.scarce_sample_size is not None
            and self.full_sample_size is not None
            and self.scarce_sample_size >= self.full_sample_size
        ):
            raise ValueError(
                f"scarce_sample_size ({self.scarce_sample_size}) must be smaller than "
                f"full_sample_size ({self.full_sample_size})"
            )
        require_finite("h1_threshold_pp", self.h1_threshold_pp)
        if not math.isfinite(self.confidence_level) or not 0.0 < self.confidence_level < 1.0:
            raise ValueError(
                f"confidence_level must be strictly in (0, 1), got {self.confidence_level!r}"
            )

    @property
    def effective_metric(self) -> AccuracyMetric:
        """Default evaluation metric matching Run mode unless explicitly overridden."""
        if self.metric is not None:
            return self.metric
        return "ema_test_acc" if self.mode == "sweep" else "ema_val_acc"


@dataclass(frozen=True)
class AnalysisReport:
    """Complete output of merging Shards, running statistical tests, and rendering outputs."""

    dataset: str
    mode: RunMode
    metric: AccuracyMetric
    confidence_level: float
    merged: MergedShardDataset
    arm_summaries: tuple[ArmSampleSummary, ...]
    hypotheses: dict[str, HypothesisVerdict]
    mcnemar_results: tuple[PairedMcNemarComparison, ...]
    generated_files: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        """Serialize this analysis report to JSON-compatible primitives."""
        return {
            "dataset": self.dataset,
            "mode": self.mode,
            "metric": self.metric,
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
    return {
        "ema_test_acc": "ema_test_loss",
        "test_acc": "test_loss",
        "ema_val_acc": "ema_val_loss",
        "val_acc": "val_loss",
    }[metric]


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


def _build_mcnemar_comparisons(
    probes: Sequence[ProbeResult],
) -> tuple[PairedMcNemarComparison, ...]:
    grouped: dict[tuple[str, int, int, ProbeTargetSplit, bool], dict[str, ProbeResult]] = {}
    for probe in probes:
        if not probe.predictions:
            continue
        key = (probe.dataset, probe.sample_size, probe.seed, probe.target_split, probe.use_ema)
        grouped.setdefault(key, {})[probe.arm] = probe

    comparisons: list[PairedMcNemarComparison] = []
    for (dataset, sample_size, seed, target_split, use_ema), by_arm in sorted(grouped.items()):
        if len(by_arm) < 2:
            continue
        matched_any = False
        for arm_a, arm_b in _STANDARD_MCNEMAR_PAIRS:
            if arm_a in by_arm and arm_b in by_arm:
                result = compute_mcnemar_test(
                    by_arm[arm_a].predictions,
                    by_arm[arm_b].predictions,
                    model_a=arm_a,
                    model_b=arm_b,
                )
                comparisons.append(
                    PairedMcNemarComparison(
                        dataset=dataset,
                        sample_size=sample_size,
                        seed=seed,
                        target_split=target_split,
                        use_ema=use_ema,
                        arm_a=arm_a,
                        arm_b=arm_b,
                        result=result,
                    )
                )
                matched_any = True
        if not matched_any:
            arm_a, arm_b = sorted(by_arm)[:2]
            result = compute_mcnemar_test(
                by_arm[arm_a].predictions,
                by_arm[arm_b].predictions,
                model_a=arm_a,
                model_b=arm_b,
            )
            comparisons.append(
                PairedMcNemarComparison(
                    dataset=dataset,
                    sample_size=sample_size,
                    seed=seed,
                    target_split=target_split,
                    use_ema=use_ema,
                    arm_a=arm_a,
                    arm_b=arm_b,
                    result=result,
                )
            )
    return tuple(comparisons)


def run_analysis(
    shard_dirs: Sequence[Path],
    output_dir: Path,
    config: AnalysisConfig,
    *,
    probe_dirs: Sequence[Path] | None = None,
    render_figures: bool = True,
) -> AnalysisReport:
    """Merge Shard outputs, evaluate hypotheses and McNemar tests, and write defense artifacts."""
    from looped_convnext.figures import write_analysis_tables_and_figures

    metric = config.effective_metric
    merged = merge_shard_outputs(
        shard_dirs,
        dataset=config.dataset,
        mode=config.mode,
        probe_dirs=probe_dirs,
        expected_arms=config.expected_arms,
        expected_sample_sizes=config.expected_sample_sizes,
        expected_seeds=config.expected_seeds,
        raise_on_conflict=not config.allow_conflicts,
    )
    arm_summaries = _build_arm_summaries(
        merged.runs,
        metric=metric,
        confidence=config.confidence_level,
    )
    hypotheses = evaluate_hypotheses(
        merged.runs,
        dataset=config.dataset,
        metric=metric,
        scarce_sample_size=config.scarce_sample_size,
        full_sample_size=config.full_sample_size,
        h1_threshold_pp=config.h1_threshold_pp,
        confidence=config.confidence_level,
    )
    mcnemar_results = _build_mcnemar_comparisons(merged.probes)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    generated = write_analysis_tables_and_figures(
        output_dir=out_path,
        dataset=config.dataset,
        mode=config.mode,
        metric=metric,
        confidence_level=config.confidence_level,
        merged=merged,
        arm_summaries=arm_summaries,
        hypotheses=hypotheses,
        mcnemar_results=mcnemar_results,
        h1_threshold_pp=config.h1_threshold_pp,
        render_figures=render_figures,
    )

    summary_path = out_path / "analysis_summary.json"
    generated["analysis_summary.json"] = str(summary_path)
    report = AnalysisReport(
        dataset=config.dataset,
        mode=config.mode,
        metric=metric,
        confidence_level=config.confidence_level,
        merged=merged,
        arm_summaries=arm_summaries,
        hypotheses=hypotheses,
        mcnemar_results=mcnemar_results,
        generated_files=generated,
    )
    _write_json_atomic(summary_path, report.to_dict())
    return report
