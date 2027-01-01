"""Resumable Shard orchestration for Pilot validation gates and full Sweeps."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from typing import Any, Final, Literal

from looped_convnext.models.registry import is_repeated_arm, registered_arms
from looped_convnext.runner import NonFiniteMetricError, run_experiment
from looped_convnext.types import (
    VALID_PRECISION_MODES,
    ArtifactStore,
    DatasetAdapter,
    DatasetSplitBundle,
    PrecisionMode,
    ResidualScaleMode,
    RunConfig,
    RunMode,
    RunResult,
    normalize_seeds,
    validate_residual_scale,
    validate_safe_artifact_id,
)

DEFAULT_SWEEP_ARMS: Final[tuple[str, ...]] = (
    "Distinct",
    "Looped",
    "Looped-SpatialUntied",
    "Narrow",
    "Short",
)
PATHMNIST_SWEEP_SAMPLE_SIZES: Final[tuple[int, ...]] = (450, 2250, 9000, 89996)
CIFAR10_SWEEP_SAMPLE_SIZES: Final[tuple[int, ...]] = (500, 45000)
DEFAULT_PILOT_LRS: Final[tuple[float, ...]] = (5e-4, 1e-3, 2e-3)
DEFAULT_PILOT_RESIDUAL_SCALES: Final[tuple[ResidualScaleMode, ...]] = ("1.0", "1/R")

CheckpointRetention = Literal["all", "probe_targets", "none"]
VALID_CHECKPOINT_RETENTIONS: Final[tuple[CheckpointRetention, ...]] = (
    "all",
    "probe_targets",
    "none",
)
GoDecision = Literal["go", "no-go"]


@dataclass(frozen=True)
class _DatasetDefaults:
    image_size: int
    num_classes: int
    projected_sweep_runs: int | None = None


@dataclass(frozen=True)
class _LrMeanMetrics:
    ema_val_acc: float
    ema_val_loss: float


_DATASET_DEFAULTS: Final[dict[str, _DatasetDefaults]] = {
    "pathmnist": _DatasetDefaults(image_size=64, num_classes=9, projected_sweep_runs=100),
    "cifar10": _DatasetDefaults(image_size=32, num_classes=10, projected_sweep_runs=50),
    "synthetic": _DatasetDefaults(image_size=64, num_classes=9, projected_sweep_runs=None),
}
_DEFAULT_SWEEP_SIZES: Final[dict[str, tuple[int, ...]]] = {
    "pathmnist": PATHMNIST_SWEEP_SAMPLE_SIZES,
    "cifar10": CIFAR10_SWEEP_SAMPLE_SIZES,
    "synthetic": (8, 16),
}
_DEFAULT_PILOT_SIZES: Final[dict[str, tuple[int, ...]]] = {
    "pathmnist": (2250,),
    "cifar10": (500,),
    "synthetic": (8,),
}


def _resolve_dataset_geometry(
    dataset: str,
    image_size: int | None,
    num_classes: int | None,
) -> tuple[int, int]:
    defaults = _DATASET_DEFAULTS.get(dataset)
    resolved_image_size = (
        image_size
        if image_size is not None
        else (defaults.image_size if defaults is not None else None)
    )
    resolved_num_classes = (
        num_classes
        if num_classes is not None
        else (defaults.num_classes if defaults is not None else None)
    )
    if resolved_image_size is None or resolved_num_classes is None:
        raise ValueError(
            f"image_size and num_classes must be supplied for unknown dataset {dataset!r}"
        )
    return resolved_image_size, resolved_num_classes


def _validate_positive_int_tuple(name: str, values: tuple[int, ...]) -> tuple[int, ...]:
    if not values:
        raise ValueError(f"{name} must be non-empty")
    for item in values:
        if isinstance(item, bool) or not isinstance(item, int) or item <= 0:
            raise ValueError(f"{name} entries must be positive integers, got {item!r}")
    if len(set(values)) != len(values):
        raise ValueError(f"{name} must not contain duplicates: {values!r}")
    return values


def _resolve_sample_sizes(
    dataset: str,
    sample_sizes: tuple[int, ...] | None,
    *,
    mode: RunMode,
) -> tuple[int, ...]:
    if sample_sizes is not None:
        return _validate_positive_int_tuple("sample_sizes", tuple(sample_sizes))
    table = _DEFAULT_PILOT_SIZES if mode == "pilot" else _DEFAULT_SWEEP_SIZES
    defaults = table.get(dataset)
    if defaults is None:
        raise ValueError(f"sample_sizes must be supplied for unknown dataset {dataset!r}")
    return defaults


def _validate_arms(arms: tuple[str, ...]) -> tuple[str, ...]:
    if not arms:
        raise ValueError("arms must be non-empty")
    if len(set(arms)) != len(arms):
        raise ValueError(f"arms must not contain duplicates: {arms!r}")
    available = set(registered_arms())
    for arm in arms:
        if arm not in available:
            supported = ", ".join(sorted(available))
            raise ValueError(f"Unknown Arm {arm!r}. Registered Arms: {supported}")
    return tuple(arms)


def _validate_retention(retention: CheckpointRetention) -> CheckpointRetention:
    if retention not in VALID_CHECKPOINT_RETENTIONS:
        raise ValueError(f"unsupported checkpoint_retention: {retention!r}")
    return retention


def _default_report_name(prefix: str, dataset: str, seeds: tuple[int, ...]) -> str:
    seed_label = "-".join(str(seed) for seed in seeds)
    return f"{prefix}__{dataset}__s{seed_label}"


def _validate_common_shard_fields(
    *,
    dataset: str,
    seeds: tuple[int, ...],
    arms: tuple[str, ...],
    sample_sizes: tuple[int, ...] | None,
    image_size: int | None,
    num_classes: int | None,
    precision: PrecisionMode,
    checkpoint_retention: CheckpointRetention,
    probe_sample_sizes: tuple[int, ...] | None,
    report_name: str | None,
    report_prefix: str,
    mode: RunMode,
) -> tuple[
    tuple[int, ...],
    tuple[str, ...],
    tuple[int, ...],
    int,
    int,
    tuple[int, ...] | None,
    str,
]:
    if not dataset or dataset != dataset.strip():
        raise ValueError(f"dataset must be non-empty without whitespace, got {dataset!r}")
    norm_seeds = normalize_seeds(tuple(seeds))
    norm_arms = _validate_arms(tuple(arms))
    resolved_sizes = _resolve_sample_sizes(dataset, sample_sizes, mode=mode)
    resolved_image_size, resolved_num_classes = _resolve_dataset_geometry(
        dataset,
        image_size,
        num_classes,
    )
    if precision not in VALID_PRECISION_MODES:
        raise ValueError(f"unsupported precision mode: {precision!r}")
    _validate_retention(checkpoint_retention)
    validated_probe_sizes: tuple[int, ...] | None = None
    if probe_sample_sizes is not None:
        validated_probe_sizes = _validate_positive_int_tuple(
            "probe_sample_sizes",
            tuple(probe_sample_sizes),
        )
        missing_sizes = [size for size in validated_probe_sizes if size not in resolved_sizes]
        if missing_sizes:
            raise ValueError(
                f"probe_sample_sizes {missing_sizes!r} must be present in "
                f"sample_sizes {resolved_sizes!r}"
            )
    resolved_report = (
        validate_safe_artifact_id(report_name, label="report name")
        if report_name is not None
        else validate_safe_artifact_id(
            _default_report_name(report_prefix, dataset, norm_seeds),
            label="report name",
        )
    )
    return (
        norm_seeds,
        norm_arms,
        resolved_sizes,
        resolved_image_size,
        resolved_num_classes,
        validated_probe_sizes,
        resolved_report,
    )


def _format_lr_tag(lr: float) -> str:
    return f"{lr:.8g}".replace(".", "p").replace("+", "")


def _format_residual_scale_tag(residual_scale: ResidualScaleMode) -> str:
    return "1p0" if residual_scale == "1.0" else "1overR"


def _pilot_run_id_suffix(lr: float, residual_scale: ResidualScaleMode) -> str:
    return f"pilot__lr{_format_lr_tag(lr)}__rs{_format_residual_scale_tag(residual_scale)}"


class _PilotLockoutDatasetAdapter:
    """Guard refusing test-split access during Pilot Shards."""

    def __init__(self, inner: DatasetAdapter) -> None:
        self._inner = inner

    def load_splits(
        self,
        *,
        sample_size: int,
        seed: int,
        mode: RunMode,
    ) -> DatasetSplitBundle:
        if mode != "pilot":
            raise ValueError(f"Pilot lockout requires mode='pilot', got {mode!r}")
        bundle = self._inner.load_splits(sample_size=sample_size, seed=seed, mode="pilot")
        if bundle.test is not None:
            raise ValueError("Pilot mode refuses non-None test split in DatasetSplitBundle")
        return bundle


def _is_finite_float(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_valid_completed_result(result: RunResult, config: RunConfig) -> bool:
    if (
        result.run_id != config.run_id
        or result.dataset != config.dataset
        or result.arm != config.arm
        or result.sample_size != config.sample_size
        or result.seed != config.seed
        or result.mode != config.mode
    ):
        return False
    if isinstance(result.steps_completed, bool) or result.steps_completed != config.steps:
        return False
    required_floats = (
        result.final_train_loss,
        result.val_loss,
        result.val_acc,
        result.ema_val_loss,
        result.ema_val_acc,
        result.wall_seconds,
    )
    if not all(_is_finite_float(val) for val in required_floats):
        return False
    if config.mode == "sweep":
        test_floats = (
            result.test_loss,
            result.test_acc,
            result.ema_test_loss,
            result.ema_test_acc,
        )
        if any(val is None or not _is_finite_float(val) for val in test_floats):
            return False
    if result.peak_vram_mb is not None and (
        not _is_finite_float(result.peak_vram_mb) or result.peak_vram_mb < 0.0
    ):
        return False
    return True


def _try_load_completed_run(store: ArtifactStore, config: RunConfig) -> RunResult | None:
    if not store.has_metrics(config.run_id):
        return None
    try:
        payload = store.load_metrics(config.run_id)
        result = RunResult.from_dict(payload)
    except (OSError, json.JSONDecodeError, TypeError, ValueError, KeyError):
        return None
    if not _is_valid_completed_result(result, config):
        return None
    return result


def _resolve_retained_sample_sizes(
    retention: CheckpointRetention,
    sample_sizes: tuple[int, ...],
    probe_sample_sizes: tuple[int, ...] | None,
) -> tuple[int, ...]:
    if retention == "all":
        return sample_sizes
    if retention == "none":
        return ()
    if probe_sample_sizes is not None:
        return _validate_positive_int_tuple("probe_sample_sizes", tuple(probe_sample_sizes))
    return tuple(dict.fromkeys((min(sample_sizes), max(sample_sizes))))


def _execute_or_resume_run(
    run_cfg: RunConfig,
    dataset_adapter: DatasetAdapter,
    store: ArtifactStore,
    *,
    resume: bool,
    retained_sizes: frozenset[int],
) -> tuple[RunResult, bool, bool]:
    """Execute or resume a single Run without deleting skipped Runs' checkpoints."""
    loaded = _try_load_completed_run(store, run_cfg) if resume else None
    if loaded is not None:
        return loaded, True, store.has_checkpoint(loaded.run_id)
    result = run_experiment(run_cfg, dataset_adapter, store)
    if result.sample_size not in retained_sizes:
        store.delete_checkpoint(result.run_id)
    return result, False, store.has_checkpoint(result.run_id)


def _mean_metrics_by_lr(
    candidates: list[PilotCandidateResult],
) -> dict[float, _LrMeanMetrics]:
    grouped: dict[float, list[PilotCandidateResult]] = {}
    for candidate in candidates:
        if candidate.diverged or candidate.ema_val_loss is None:
            continue
        grouped.setdefault(candidate.lr, []).append(candidate)
    result: dict[float, _LrMeanMetrics] = {}
    for lr, items in grouped.items():
        losses = [item.ema_val_loss for item in items if item.ema_val_loss is not None]
        result[lr] = _LrMeanMetrics(
            ema_val_acc=sum(item.ema_val_acc for item in items) / len(items),
            ema_val_loss=sum(losses) / len(losses),
        )
    return result


def _best_lr_entry(by_lr: dict[float, _LrMeanMetrics]) -> tuple[float, _LrMeanMetrics]:
    return max(
        by_lr.items(),
        key=lambda item: (item[1].ema_val_acc, -item[1].ema_val_loss, -item[0]),
    )


@dataclass(frozen=True)
class PilotShardConfig:
    """Configuration for a validation-only Pilot Shard."""

    dataset: str
    seeds: tuple[int, ...] = (0,)
    arms: tuple[str, ...] = DEFAULT_SWEEP_ARMS
    sample_sizes: tuple[int, ...] | None = None
    lrs: tuple[float, ...] = DEFAULT_PILOT_LRS
    residual_scales: tuple[ResidualScaleMode, ...] = DEFAULT_PILOT_RESIDUAL_SCALES
    steps: int = 6000
    batch_size: int = 128
    image_size: int | None = None
    num_classes: int | None = None
    weight_decay: float = 0.05
    warmup_steps: int | None = None
    ema_decay: float = 0.999
    precision: PrecisionMode = "auto"
    device: str = "cpu"
    resume: bool = True
    checkpoint_retention: CheckpointRetention = "none"
    probe_sample_sizes: tuple[int, ...] | None = None
    projected_sweep_runs: int | None = None
    max_estimated_sweep_hours: float = 24.0
    max_vram_mb: float = 15_000.0
    min_val_acc: float | None = None
    report_name: str | None = None

    def __post_init__(self) -> None:
        (
            norm_seeds,
            norm_arms,
            resolved_sizes,
            resolved_image_size,
            resolved_num_classes,
            validated_probe_sizes,
            resolved_report,
        ) = _validate_common_shard_fields(
            dataset=self.dataset,
            seeds=self.seeds,
            arms=self.arms,
            sample_sizes=self.sample_sizes,
            image_size=self.image_size,
            num_classes=self.num_classes,
            precision=self.precision,
            checkpoint_retention=self.checkpoint_retention,
            probe_sample_sizes=self.probe_sample_sizes,
            report_name=self.report_name,
            report_prefix="pilot_report",
            mode="pilot",
        )
        object.__setattr__(self, "seeds", norm_seeds)
        object.__setattr__(self, "arms", norm_arms)
        object.__setattr__(self, "sample_sizes", resolved_sizes)
        object.__setattr__(self, "image_size", resolved_image_size)
        object.__setattr__(self, "num_classes", resolved_num_classes)
        object.__setattr__(self, "probe_sample_sizes", validated_probe_sizes)
        object.__setattr__(self, "report_name", resolved_report)

        if not self.lrs:
            raise ValueError("lrs must be non-empty")
        for lr in self.lrs:
            if not _is_finite_float(lr) or lr <= 0.0:
                raise ValueError(f"lrs entries must be positive finite floats, got {lr!r}")
        if len(set(self.lrs)) != len(self.lrs):
            raise ValueError(f"lrs must not contain duplicates: {self.lrs!r}")
        object.__setattr__(self, "lrs", tuple(float(lr) for lr in self.lrs))

        if not self.residual_scales:
            raise ValueError("residual_scales must be non-empty")
        for rs in self.residual_scales:
            validate_residual_scale(rs)
        if len(set(self.residual_scales)) != len(self.residual_scales):
            raise ValueError(
                f"residual_scales must not contain duplicates: {self.residual_scales!r}"
            )
        object.__setattr__(self, "residual_scales", tuple(self.residual_scales))

        if self.projected_sweep_runs is None:
            defaults = _DATASET_DEFAULTS.get(self.dataset)
            default_runs = (
                defaults.projected_sweep_runs
                if defaults is not None and defaults.projected_sweep_runs is not None
                else len(norm_arms) * len(resolved_sizes) * 5
            )
            object.__setattr__(self, "projected_sweep_runs", default_runs)
        elif isinstance(self.projected_sweep_runs, bool) or self.projected_sweep_runs <= 0:
            raise ValueError(
                f"projected_sweep_runs must be positive, got {self.projected_sweep_runs!r}"
            )

        if not _is_finite_float(self.max_estimated_sweep_hours) or (
            self.max_estimated_sweep_hours <= 0.0
        ):
            raise ValueError(
                "max_estimated_sweep_hours must be positive, "
                f"got {self.max_estimated_sweep_hours!r}"
            )
        if not _is_finite_float(self.max_vram_mb) or self.max_vram_mb <= 0.0:
            raise ValueError(f"max_vram_mb must be positive, got {self.max_vram_mb!r}")

        if self.min_val_acc is None:
            object.__setattr__(self, "min_val_acc", 1.0 / float(resolved_num_classes))
        elif not _is_finite_float(self.min_val_acc) or not 0.0 <= self.min_val_acc <= 1.0:
            raise ValueError(f"min_val_acc must lie in [0, 1], got {self.min_val_acc!r}")

    def expand_run_configs(self) -> tuple[RunConfig, ...]:
        """Expand the deterministic Pilot candidate matrix."""
        assert self.sample_sizes is not None
        assert self.image_size is not None
        assert self.num_classes is not None
        configs: list[RunConfig] = []
        for seed in self.seeds:
            for sample_size in self.sample_sizes:
                for arm in self.arms:
                    allowed_scales: tuple[ResidualScaleMode, ...] = (
                        self.residual_scales if is_repeated_arm(arm) else ("1.0",)
                    )
                    for residual_scale in allowed_scales:
                        for lr in self.lrs:
                            configs.append(
                                RunConfig(
                                    dataset=self.dataset,
                                    arm=arm,
                                    sample_size=sample_size,
                                    seed=seed,
                                    steps=self.steps,
                                    batch_size=self.batch_size,
                                    image_size=self.image_size,
                                    num_classes=self.num_classes,
                                    lr=lr,
                                    weight_decay=self.weight_decay,
                                    warmup_steps=self.warmup_steps,
                                    ema_decay=self.ema_decay,
                                    mode="pilot",
                                    precision=self.precision,
                                    residual_scale=residual_scale,
                                    device=self.device,
                                    run_id_suffix=_pilot_run_id_suffix(lr, residual_scale),
                                )
                            )
        return tuple(configs)


@dataclass(frozen=True)
class PilotCandidateResult:
    """Summary metrics for one Pilot candidate Run."""

    run_id: str
    arm: str
    sample_size: int
    seed: int
    lr: float
    residual_scale: ResidualScaleMode
    val_loss: float | None
    val_acc: float
    ema_val_loss: float | None
    ema_val_acc: float
    wall_seconds: float
    peak_vram_mb: float | None
    skipped: bool
    checkpoint_retained: bool
    diverged: bool = False
    error: str | None = None


@dataclass(frozen=True)
class PilotReport:
    """Go/No-Go report emitted by a Pilot Shard."""

    dataset: str
    seeds: tuple[int, ...]
    arms: tuple[str, ...]
    sample_sizes: tuple[int, ...]
    lrs: tuple[float, ...]
    residual_scales: tuple[ResidualScaleMode, ...]
    total_runs: int
    executed_runs: int
    skipped_runs: int
    seconds_per_run_mean: float
    seconds_per_run_max: float
    peak_vram_mb_max: float | None
    projected_sweep_runs: int
    estimated_sweep_hours: float
    best_val_acc_per_arm: dict[str, float]
    recommended_lr_per_arm: dict[str, float | None]
    recommended_residual_scale: ResidualScaleMode
    go_decision: GoDecision
    no_go_reasons: tuple[str, ...]
    candidates: tuple[PilotCandidateResult, ...]
    diverged_runs: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize this report to a JSON-compatible dictionary."""
        return asdict(self)


def _load_prior_diverged_candidates(
    store: ArtifactStore,
    report_name: str,
) -> dict[str, PilotCandidateResult]:
    try:
        raw = store.load_report(report_name)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError):
        return {}
    entries = raw.get("candidates")
    if not isinstance(entries, list):
        return {}
    diverged: dict[str, PilotCandidateResult] = {}
    for entry in entries:
        if not isinstance(entry, dict) or not entry.get("diverged"):
            continue
        run_id = entry.get("run_id")
        if not isinstance(run_id, str):
            continue
        try:
            diverged[run_id] = PilotCandidateResult(
                run_id=run_id,
                arm=str(entry["arm"]),
                sample_size=int(entry["sample_size"]),
                seed=int(entry["seed"]),
                lr=float(entry["lr"]),
                residual_scale=entry["residual_scale"],
                val_loss=None,
                val_acc=0.0,
                ema_val_loss=None,
                ema_val_acc=0.0,
                wall_seconds=0.0,
                peak_vram_mb=None,
                skipped=True,
                checkpoint_retained=False,
                diverged=True,
                error=str(entry["error"]) if entry.get("error") is not None else None,
            )
        except (KeyError, TypeError, ValueError):
            continue
    return diverged


def _select_recommended_residual_scale(
    candidates: list[PilotCandidateResult],
    residual_scales: tuple[ResidualScaleMode, ...],
) -> ResidualScaleMode:
    repeated_arms = sorted(
        {c.arm for c in candidates if is_repeated_arm(c.arm) and not c.diverged}
    )
    if not repeated_arms:
        return "1.0"

    best_scale: ResidualScaleMode = residual_scales[0]
    best_key: tuple[float, float, int] | None = None
    for scale in residual_scales:
        arm_scores: list[_LrMeanMetrics] = []
        for arm in repeated_arms:
            matching = [
                c
                for c in candidates
                if c.arm == arm and c.residual_scale == scale and not c.diverged
            ]
            if not matching:
                continue
            by_lr = _mean_metrics_by_lr(matching)
            if not by_lr:
                continue
            _, best_metrics = _best_lr_entry(by_lr)
            arm_scores.append(best_metrics)
        if not arm_scores:
            continue
        mean_acc = sum(score.ema_val_acc for score in arm_scores) / len(arm_scores)
        mean_loss = sum(score.ema_val_loss for score in arm_scores) / len(arm_scores)
        prefer_standard = 1 if scale == "1.0" else 0
        key = (mean_acc, -mean_loss, prefer_standard)
        if best_key is None or key > best_key:
            best_key = key
            best_scale = scale
    return best_scale


def run_pilot_shard(
    config: PilotShardConfig,
    dataset_adapter: DatasetAdapter,
    store: ArtifactStore,
) -> PilotReport:
    """Execute a validation-only Pilot Shard and persist its Go/No-Go report."""
    assert config.sample_sizes is not None
    assert config.projected_sweep_runs is not None
    assert config.min_val_acc is not None
    assert config.report_name is not None
    guarded_adapter = _PilotLockoutDatasetAdapter(dataset_adapter)
    retained_sizes = frozenset(
        _resolve_retained_sample_sizes(
            config.checkpoint_retention,
            config.sample_sizes,
            config.probe_sample_sizes,
        )
    )
    prior_diverged = (
        _load_prior_diverged_candidates(store, config.report_name) if config.resume else {}
    )

    run_configs = config.expand_run_configs()
    candidates: list[PilotCandidateResult] = []
    executed_runs = 0
    skipped_runs = 0
    diverged_runs = 0

    for run_cfg in run_configs:
        if config.resume and run_cfg.run_id in prior_diverged:
            candidates.append(prior_diverged[run_cfg.run_id])
            skipped_runs += 1
            diverged_runs += 1
            continue

        try:
            result, skipped, retained = _execute_or_resume_run(
                run_cfg,
                guarded_adapter,
                store,
                resume=config.resume,
                retained_sizes=retained_sizes,
            )
        except NonFiniteMetricError as exc:
            store.delete_checkpoint(run_cfg.run_id)
            executed_runs += 1
            diverged_runs += 1
            candidates.append(
                PilotCandidateResult(
                    run_id=run_cfg.run_id,
                    arm=run_cfg.arm,
                    sample_size=run_cfg.sample_size,
                    seed=run_cfg.seed,
                    lr=run_cfg.lr,
                    residual_scale=run_cfg.residual_scale,
                    val_loss=None,
                    val_acc=0.0,
                    ema_val_loss=None,
                    ema_val_acc=0.0,
                    wall_seconds=0.0,
                    peak_vram_mb=None,
                    skipped=False,
                    checkpoint_retained=False,
                    diverged=True,
                    error=str(exc),
                )
            )
            continue

        if skipped:
            skipped_runs += 1
        else:
            executed_runs += 1
        candidates.append(
            PilotCandidateResult(
                run_id=result.run_id,
                arm=result.arm,
                sample_size=result.sample_size,
                seed=result.seed,
                lr=run_cfg.lr,
                residual_scale=run_cfg.residual_scale,
                val_loss=result.val_loss,
                val_acc=result.val_acc,
                ema_val_loss=result.ema_val_loss,
                ema_val_acc=result.ema_val_acc,
                wall_seconds=result.wall_seconds,
                peak_vram_mb=result.peak_vram_mb,
                skipped=skipped,
                checkpoint_retained=retained,
            )
        )

    valid_candidates = [c for c in candidates if not c.diverged]
    if valid_candidates:
        wall_times = [c.wall_seconds for c in valid_candidates]
        seconds_per_run_mean = sum(wall_times) / len(wall_times)
        seconds_per_run_max = max(wall_times)
        vram_values = [c.peak_vram_mb for c in valid_candidates if c.peak_vram_mb is not None]
        peak_vram_mb_max = max(vram_values) if vram_values else None
    else:
        seconds_per_run_mean = 0.0
        seconds_per_run_max = 0.0
        peak_vram_mb_max = None
    estimated_sweep_hours = (seconds_per_run_mean * config.projected_sweep_runs) / 3600.0

    recommended_residual_scale = _select_recommended_residual_scale(
        valid_candidates,
        config.residual_scales,
    )
    best_val_acc_per_arm: dict[str, float] = {}
    recommended_lr_per_arm: dict[str, float | None] = {}
    no_go_reasons: list[str] = []

    for arm in config.arms:
        arm_valid = [c for c in valid_candidates if c.arm == arm]
        if not arm_valid:
            best_val_acc_per_arm[arm] = 0.0
            recommended_lr_per_arm[arm] = None
            no_go_reasons.append(f"all Pilot candidates diverged for Arm {arm!r}")
            continue
        best_val_acc_per_arm[arm] = max(c.ema_val_acc for c in arm_valid)
        target_scale: ResidualScaleMode = (
            recommended_residual_scale if is_repeated_arm(arm) else "1.0"
        )
        scoped = [c for c in arm_valid if c.residual_scale == target_scale]
        by_lr = _mean_metrics_by_lr(scoped if scoped else arm_valid)
        recommended_lr_per_arm[arm] = _best_lr_entry(by_lr)[0]

    if estimated_sweep_hours > config.max_estimated_sweep_hours:
        no_go_reasons.append(
            f"estimated_sweep_hours ({estimated_sweep_hours:.3f}) exceeds "
            f"max_estimated_sweep_hours ({config.max_estimated_sweep_hours:.3f})"
        )
    if peak_vram_mb_max is not None and peak_vram_mb_max > config.max_vram_mb:
        no_go_reasons.append(
            f"peak_vram_mb_max ({peak_vram_mb_max:.1f}) exceeds "
            f"max_vram_mb ({config.max_vram_mb:.1f})"
        )
    for arm, best_acc in best_val_acc_per_arm.items():
        if recommended_lr_per_arm[arm] is None:
            continue
        if best_acc < config.min_val_acc:
            no_go_reasons.append(
                f"Arm {arm!r} best ema_val_acc ({best_acc:.4f}) is below "
                f"min_val_acc ({config.min_val_acc:.4f})"
            )

    go_decision: GoDecision = "go" if not no_go_reasons else "no-go"
    report = PilotReport(
        dataset=config.dataset,
        seeds=config.seeds,
        arms=config.arms,
        sample_sizes=config.sample_sizes,
        lrs=config.lrs,
        residual_scales=config.residual_scales,
        total_runs=len(candidates),
        executed_runs=executed_runs,
        skipped_runs=skipped_runs,
        diverged_runs=diverged_runs,
        seconds_per_run_mean=seconds_per_run_mean,
        seconds_per_run_max=seconds_per_run_max,
        peak_vram_mb_max=peak_vram_mb_max,
        projected_sweep_runs=config.projected_sweep_runs,
        estimated_sweep_hours=estimated_sweep_hours,
        best_val_acc_per_arm=best_val_acc_per_arm,
        recommended_lr_per_arm=recommended_lr_per_arm,
        recommended_residual_scale=recommended_residual_scale,
        go_decision=go_decision,
        no_go_reasons=tuple(no_go_reasons),
        candidates=tuple(candidates),
    )
    store.save_report(config.report_name, report.to_dict())
    return report


@dataclass(frozen=True)
class SweepShardConfig:
    """Configuration for a deterministic multi-seed Sweep Shard."""

    dataset: str
    seeds: tuple[int, ...] = (0, 1, 2)
    arms: tuple[str, ...] = DEFAULT_SWEEP_ARMS
    sample_sizes: tuple[int, ...] | None = None
    steps: int = 6000
    batch_size: int = 128
    image_size: int | None = None
    num_classes: int | None = None
    lr: float = 1e-3
    lr_per_arm: dict[str, float] | None = None
    weight_decay: float = 0.05
    warmup_steps: int | None = None
    ema_decay: float = 0.999
    precision: PrecisionMode = "auto"
    residual_scale: ResidualScaleMode = "1.0"
    device: str = "cpu"
    resume: bool = True
    checkpoint_retention: CheckpointRetention = "probe_targets"
    probe_sample_sizes: tuple[int, ...] | None = None
    report_name: str | None = None

    def __post_init__(self) -> None:
        (
            norm_seeds,
            norm_arms,
            resolved_sizes,
            resolved_image_size,
            resolved_num_classes,
            validated_probe_sizes,
            resolved_report,
        ) = _validate_common_shard_fields(
            dataset=self.dataset,
            seeds=self.seeds,
            arms=self.arms,
            sample_sizes=self.sample_sizes,
            image_size=self.image_size,
            num_classes=self.num_classes,
            precision=self.precision,
            checkpoint_retention=self.checkpoint_retention,
            probe_sample_sizes=self.probe_sample_sizes,
            report_name=self.report_name,
            report_prefix="shard_summary",
            mode="sweep",
        )
        object.__setattr__(self, "seeds", norm_seeds)
        object.__setattr__(self, "arms", norm_arms)
        object.__setattr__(self, "sample_sizes", resolved_sizes)
        object.__setattr__(self, "image_size", resolved_image_size)
        object.__setattr__(self, "num_classes", resolved_num_classes)
        object.__setattr__(self, "probe_sample_sizes", validated_probe_sizes)
        object.__setattr__(self, "report_name", resolved_report)

        if not _is_finite_float(self.lr) or self.lr <= 0.0:
            raise ValueError(f"lr must be a positive finite float, got {self.lr!r}")
        if self.lr_per_arm is not None:
            available = set(registered_arms())
            validated_lrs: dict[str, float] = {}
            for arm, arm_lr in self.lr_per_arm.items():
                if arm not in available:
                    supported = ", ".join(sorted(available))
                    raise ValueError(
                        f"Unknown Arm {arm!r} in lr_per_arm. Registered Arms: {supported}"
                    )
                if not _is_finite_float(arm_lr) or arm_lr <= 0.0:
                    raise ValueError(
                        f"lr_per_arm[{arm!r}] must be a positive finite float, got {arm_lr!r}"
                    )
                validated_lrs[arm] = float(arm_lr)
            object.__setattr__(self, "lr_per_arm", validated_lrs)
        validate_residual_scale(self.residual_scale)

    def expand_run_configs(self) -> tuple[RunConfig, ...]:
        """Expand the deterministic matrix of seed, Sample Size, and Arm Runs."""
        assert self.sample_sizes is not None
        assert self.image_size is not None
        assert self.num_classes is not None
        configs: list[RunConfig] = []
        for seed in self.seeds:
            for sample_size in self.sample_sizes:
                for arm in self.arms:
                    arm_lr = (
                        self.lr_per_arm[arm]
                        if self.lr_per_arm is not None and arm in self.lr_per_arm
                        else self.lr
                    )
                    configs.append(
                        RunConfig(
                            dataset=self.dataset,
                            arm=arm,
                            sample_size=sample_size,
                            seed=seed,
                            steps=self.steps,
                            batch_size=self.batch_size,
                            image_size=self.image_size,
                            num_classes=self.num_classes,
                            lr=arm_lr,
                            weight_decay=self.weight_decay,
                            warmup_steps=self.warmup_steps,
                            ema_decay=self.ema_decay,
                            mode="sweep",
                            precision=self.precision,
                            residual_scale=self.residual_scale,
                            device=self.device,
                            run_id_suffix="",
                        )
                    )
        return tuple(configs)


@dataclass(frozen=True)
class ShardRunSummary:
    """Summary report emitted after executing a Sweep Shard."""

    dataset: str
    mode: RunMode
    seeds: tuple[int, ...]
    arms: tuple[str, ...]
    sample_sizes: tuple[int, ...]
    checkpoint_retention: CheckpointRetention
    retained_sample_sizes: tuple[int, ...]
    total_runs: int
    executed_runs: int
    skipped_runs: int
    executed_run_ids: tuple[str, ...]
    skipped_run_ids: tuple[str, ...]
    retained_checkpoint_run_ids: tuple[str, ...]
    deleted_checkpoint_run_ids: tuple[str, ...]
    missing_checkpoint_run_ids: tuple[str, ...]
    wall_seconds_total: float
    results: tuple[RunResult, ...]
    diverged_runs: int
    diverged_run_errors: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        """Serialize this summary to a JSON-compatible dictionary."""
        return asdict(self)


def run_sweep_shard(
    config: SweepShardConfig,
    dataset_adapter: DatasetAdapter,
    store: ArtifactStore,
) -> ShardRunSummary:
    """Execute a resumable Sweep Shard and persist its summary report.

    A Run with non-finite metrics is recorded as diverged and leaves no metrics or
    checkpoint, so the Shard continues and a later resume retries that Run.
    """
    assert config.sample_sizes is not None
    assert config.report_name is not None
    retained_sizes_tuple = _resolve_retained_sample_sizes(
        config.checkpoint_retention,
        config.sample_sizes,
        config.probe_sample_sizes,
    )
    retained_sizes = frozenset(retained_sizes_tuple)

    run_configs = config.expand_run_configs()
    results: list[RunResult] = []
    executed_run_ids: list[str] = []
    skipped_run_ids: list[str] = []
    retained_checkpoint_run_ids: list[str] = []
    deleted_checkpoint_run_ids: list[str] = []
    missing_checkpoint_run_ids: list[str] = []
    diverged_run_errors: dict[str, str] = {}

    for run_cfg in run_configs:
        try:
            result, skipped, has_checkpoint = _execute_or_resume_run(
                run_cfg,
                dataset_adapter,
                store,
                resume=config.resume,
                retained_sizes=retained_sizes,
            )
        except NonFiniteMetricError as exc:
            # Artifacts from an earlier attempt would otherwise be analyzed as this Run.
            store.delete_metrics(run_cfg.run_id)
            store.delete_checkpoint(run_cfg.run_id)
            executed_run_ids.append(run_cfg.run_id)
            diverged_run_errors[run_cfg.run_id] = str(exc)
            continue
        if skipped:
            skipped_run_ids.append(result.run_id)
        else:
            executed_run_ids.append(result.run_id)

        if has_checkpoint:
            retained_checkpoint_run_ids.append(result.run_id)
        elif result.sample_size in retained_sizes:
            missing_checkpoint_run_ids.append(result.run_id)
        else:
            deleted_checkpoint_run_ids.append(result.run_id)
        results.append(result)

    summary = ShardRunSummary(
        dataset=config.dataset,
        mode="sweep",
        seeds=config.seeds,
        arms=config.arms,
        sample_sizes=config.sample_sizes,
        checkpoint_retention=config.checkpoint_retention,
        retained_sample_sizes=retained_sizes_tuple,
        total_runs=len(run_configs),
        executed_runs=len(executed_run_ids),
        skipped_runs=len(skipped_run_ids),
        executed_run_ids=tuple(executed_run_ids),
        skipped_run_ids=tuple(skipped_run_ids),
        retained_checkpoint_run_ids=tuple(retained_checkpoint_run_ids),
        deleted_checkpoint_run_ids=tuple(deleted_checkpoint_run_ids),
        missing_checkpoint_run_ids=tuple(missing_checkpoint_run_ids),
        wall_seconds_total=sum(item.wall_seconds for item in results),
        results=tuple(results),
        diverged_runs=len(diverged_run_errors),
        diverged_run_errors=diverged_run_errors,
    )
    store.save_report(config.report_name, summary.to_dict())
    return summary
