"""Shared types and seam protocols for Looped-convNet."""

from __future__ import annotations

import math
from collections.abc import Sequence, Sized
from dataclasses import asdict, dataclass
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray
from torch.utils.data import Dataset

PrecisionMode = Literal["auto", "fp32", "fp16", "bf16"]
ResolvedPrecision = Literal["fp32", "fp16", "bf16"]
ResidualScaleMode = Literal["1.0", "1/R"]
RunMode = Literal["pilot", "sweep"]

VALID_RESIDUAL_SCALES: tuple[ResidualScaleMode, ...] = ("1.0", "1/R")
VALID_RUN_MODES: tuple[RunMode, ...] = ("pilot", "sweep")
VALID_PRECISION_MODES: tuple[PrecisionMode, ...] = ("auto", "fp32", "fp16", "bf16")


class NonFiniteMetricError(ValueError):
    """Raised when a training, evaluation, or Probe metric becomes NaN or infinite."""


def require_finite(name: str, value: float) -> float:
    """Validate that value is finite or raise NonFiniteMetricError."""
    if not math.isfinite(value):
        raise NonFiniteMetricError(f"{name} must be finite, got {value!r}")
    return value


def validate_residual_scale(residual_scale: ResidualScaleMode) -> ResidualScaleMode:
    """Validate and return a Residual Scale mode."""
    if residual_scale not in VALID_RESIDUAL_SCALES:
        raise ValueError(f"unsupported residual_scale: {residual_scale!r}")
    return residual_scale


def normalize_seeds(seeds: Sequence[int]) -> tuple[int, ...]:
    """Validate non-negative unique integer seeds and return them sorted."""
    if not seeds:
        raise ValueError("seeds must be non-empty")
    for seed in seeds:
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError(f"seeds must be non-negative integers, got {seed!r}")
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"seeds must not contain duplicates: {tuple(seeds)!r}")
    return tuple(sorted(seeds))


def format_run_id(
    dataset: str,
    arm: str,
    sample_size: int,
    seed: int,
    suffix: str = "",
) -> str:
    """Build the canonical deterministic identifier for one Run across Shards."""
    base = f"{dataset}__{arm}__n{sample_size}__s{seed}"
    if suffix:
        return f"{base}__{suffix}"
    return base


def validate_safe_artifact_id(
    value: str,
    *,
    label: str,
    allow_leading_dot: bool = False,
) -> str:
    """Reject empty, whitespace-padded, traversal, or separator-bearing artifact names."""
    if (
        not value
        or value != value.strip()
        or (not allow_leading_dot and value.startswith("."))
        or "/" in value
        or "\\" in value
        or ".." in value
    ):
        raise ValueError(f"unsafe {label}: {value!r}")
    return value


@dataclass(frozen=True)
class PrecisionPolicy:
    """Resolved mixed-precision configuration for a Run."""

    resolved_precision: ResolvedPrecision
    use_grad_scaler: bool


@dataclass(frozen=True)
class RunConfig:
    """Configuration uniquely defining one training and evaluation Run."""

    dataset: str
    arm: str
    sample_size: int
    seed: int
    steps: int
    batch_size: int
    image_size: int
    num_classes: int
    lr: float = 1e-3
    weight_decay: float = 0.05
    warmup_steps: int | None = None
    ema_decay: float = 0.999
    mode: RunMode = "sweep"
    precision: PrecisionMode = "auto"
    residual_scale: ResidualScaleMode = "1.0"
    device: str = "cpu"
    run_id_suffix: str = ""

    def __post_init__(self) -> None:
        if not self.dataset:
            raise ValueError("dataset must be non-empty")
        if not self.arm:
            raise ValueError("arm must be non-empty")
        if self.sample_size <= 0:
            raise ValueError(f"sample_size must be positive, got {self.sample_size}")
        if self.steps <= 0:
            raise ValueError(f"steps must be positive, got {self.steps}")
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {self.batch_size}")
        if self.image_size < 4 or self.image_size % 4 != 0:
            raise ValueError(f"image_size must be a multiple of 4 >= 4, got {self.image_size}")
        if self.num_classes < 2:
            raise ValueError(f"num_classes must be >= 2, got {self.num_classes}")
        if self.lr <= 0.0:
            raise ValueError(f"lr must be positive, got {self.lr}")
        if self.weight_decay < 0.0:
            raise ValueError(f"weight_decay must be non-negative, got {self.weight_decay}")
        if self.warmup_steps is not None and not 0 <= self.warmup_steps <= self.steps:
            raise ValueError(
                f"warmup_steps must be in [0, steps], got {self.warmup_steps} "
                f"for steps={self.steps}"
            )
        if not 0.0 <= self.ema_decay < 1.0:
            raise ValueError(f"ema_decay must be in [0, 1), got {self.ema_decay}")
        if self.mode not in VALID_RUN_MODES:
            raise ValueError(f"mode must be 'pilot' or 'sweep', got {self.mode!r}")
        if self.precision not in VALID_PRECISION_MODES:
            raise ValueError(f"unsupported precision mode: {self.precision!r}")
        validate_residual_scale(self.residual_scale)
        if self.run_id_suffix:
            validate_safe_artifact_id(
                self.run_id_suffix,
                label="run_id_suffix",
                allow_leading_dot=True,
            )

    @property
    def effective_warmup_steps(self) -> int:
        """Linear warmup steps, defaulting to 5% of total Steps."""
        if self.warmup_steps is not None:
            return self.warmup_steps
        return self.steps // 20

    @property
    def run_id(self) -> str:
        """Deterministic identifier for this Run across Shards."""
        return format_run_id(
            self.dataset,
            self.arm,
            self.sample_size,
            self.seed,
            self.run_id_suffix,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize this config into JSON-compatible primitives."""
        return asdict(self)


def dataset_len(dataset: Dataset[Any]) -> int:
    """Return length of a sized PyTorch Dataset."""
    if not isinstance(dataset, Sized):
        raise TypeError("dataset must implement __len__")
    return len(dataset)


@runtime_checkable
class AuditableSplit(Protocol):
    """Optional audit interface exposing unaugmented split metadata."""

    def __len__(self) -> int:
        """Return number of samples in this split."""

    def labels_array(self) -> NDArray[np.int64]:
        """Return a copy of the split labels."""

    def source_ids_tuple(self) -> tuple[str, ...]:
        """Return ordered source identifiers for samples in this split."""

    def ordered_fingerprints(self) -> tuple[bytes, ...]:
        """Return ordered content digests of unaugmented split samples."""


@dataclass(frozen=True)
class DatasetSplitBundle:
    """Dataset splits supplied to the Experiment Runner seam."""

    train: Dataset[Any]
    val: Dataset[Any]
    test: Dataset[Any] | None
    num_classes: int
    image_size: int
    train_indices: tuple[int, ...] | None = None
    train_pool_size: int | None = None


class DatasetAdapter(Protocol):
    """Adapter interface producing stratified dataset splits for one Run."""

    def load_splits(
        self,
        *,
        sample_size: int,
        seed: int,
        mode: RunMode,
    ) -> DatasetSplitBundle:
        """Return train, validation, and optional test splits."""


@dataclass(frozen=True)
class RunResult:
    """Structured outcome persisted by the Experiment Runner."""

    run_id: str
    dataset: str
    arm: str
    sample_size: int
    seed: int
    mode: RunMode
    steps_completed: int
    param_count: int
    flops_per_image: int
    resolved_precision: ResolvedPrecision
    use_grad_scaler: bool
    final_train_loss: float
    val_loss: float
    val_acc: float
    ema_val_loss: float
    ema_val_acc: float
    test_loss: float | None
    test_acc: float | None
    ema_test_loss: float | None
    ema_test_acc: float | None
    wall_seconds: float
    config: dict[str, Any]
    peak_vram_mb: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize this result to a JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunResult:
        """Reconstruct a RunResult from a persisted metrics dictionary."""
        return cls(**data)


@dataclass(frozen=True)
class StoredJsonRecord:
    """One persisted JSON artifact read from an ArtifactStore."""

    artifact_id: str
    source: str
    payload: dict[str, Any]


class ArtifactStore(Protocol):
    """Adapter interface for persisting Run metrics and checkpoints."""

    def save_metrics(self, run_id: str, payload: dict[str, Any]) -> None:
        """Persist lightweight JSON metrics for a Run."""

    def load_metrics(self, run_id: str) -> dict[str, Any]:
        """Load persisted JSON metrics for a Run."""

    def save_checkpoint(self, run_id: str, payload: dict[str, Any]) -> None:
        """Persist a model and EMA checkpoint for a Run."""

    def load_checkpoint(self, run_id: str) -> dict[str, Any]:
        """Load a persisted checkpoint for a Run."""

    def has_metrics(self, run_id: str) -> bool:
        """Return True when persisted metrics JSON exists and parses as a valid dict."""

    def delete_metrics(self, run_id: str) -> None:
        """Remove persisted metrics JSON for a Run if present."""

    def has_checkpoint(self, run_id: str) -> bool:
        """Return True when a persisted checkpoint exists for a Run."""

    def delete_checkpoint(self, run_id: str) -> None:
        """Remove a persisted checkpoint if present without touching metrics."""

    def save_report(self, name: str, payload: dict[str, Any]) -> None:
        """Persist a summary JSON report under the store root."""

    def load_report(self, name: str) -> dict[str, Any]:
        """Load a persisted summary JSON report from the store root."""

    def save_probe(self, probe_id: str, payload: dict[str, Any]) -> None:
        """Persist JSON diagnostics for a Probe."""

    def load_probe(self, probe_id: str) -> dict[str, Any]:
        """Load persisted JSON diagnostics for a Probe."""

    def list_metrics_records(self) -> tuple[StoredJsonRecord, ...]:
        """Return all persisted Run metrics JSON records discovered under this store."""

    def list_probe_records(self) -> tuple[StoredJsonRecord, ...]:
        """Return all persisted Probe JSON records discovered under this store."""

    def save_analysis_file(self, filename: str, data: bytes) -> str:
        """Atomically persist a generated analysis artifact file and return its location."""


@dataclass(frozen=True)
class CommandResult:
    """Structured result returned by a CommandExecutor invocation."""

    args: tuple[str, ...]
    returncode: int
    stdout: str = ""
    stderr: str = ""


class CommandExecutor(Protocol):
    """Adapter interface executing external CLI commands for Colab Jobs."""

    def run(
        self,
        args: Sequence[str],
        *,
        input_text: str | None = None,
        cwd: str | None = None,
        stream_output: bool = False,
    ) -> CommandResult:
        """Execute args with optional stdin text, cwd, and live output streaming."""
