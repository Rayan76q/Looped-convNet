"""Zero-retraining mechanistic Probes and validation temperature calibration."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Literal, cast

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from looped_convnext.models.convnext_v2 import PassIndexMode, RepeatedPassProbeable
from looped_convnext.models.registry import build_model
from looped_convnext.types import (
    ArtifactStore,
    DatasetAdapter,
    ResidualScaleMode,
    RunConfig,
    RunMode,
    dataset_len,
    require_finite,
    validate_residual_scale,
    validate_safe_artifact_id,
)

ProbeTargetSplit = Literal["val", "test"]
SpatialFilterPolicy = Literal["shared", "clamp_last", "piecewise_horizon"]

VALID_PROBE_TARGET_SPLITS: tuple[ProbeTargetSplit, ...] = ("val", "test")
VALID_SPATIAL_FILTER_POLICIES: tuple[SpatialFilterPolicy, ...] = (
    "shared",
    "clamp_last",
    "piecewise_horizon",
)

DEFAULT_EXTRA_PASS_COUNTS: tuple[int, ...] = (6, 8, 10, 12)
DEFAULT_EULER_PASS_COUNTS: tuple[int, ...] = (6, 12, 24)
DEFAULT_ECE_BINS: int = 15

_MIN_TEMPERATURE: float = 0.05
_MAX_TEMPERATURE: float = 50.0


def _validate_target_split(value: str) -> ProbeTargetSplit:
    if value not in VALID_PROBE_TARGET_SPLITS:
        raise ValueError(f"target_split must be 'val' or 'test', got {value!r}")
    return value


def _validate_spatial_policy(value: str) -> SpatialFilterPolicy:
    if value not in VALID_SPATIAL_FILTER_POLICIES:
        raise ValueError(
            "spatial_policy must be 'shared', 'clamp_last', or 'piecewise_horizon', "
            f"got {value!r}"
        )
    return value


def _validate_pass_counts(counts: tuple[int, ...], name: str) -> None:
    for count in counts:
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError(f"{name} entries must be positive integers, got {count!r}")


def _validate_logits_and_labels(logits: torch.Tensor, labels: torch.Tensor) -> None:
    if logits.ndim != 2:
        raise ValueError(f"logits must be 2-D (N, C), got shape {tuple(logits.shape)}")
    if labels.ndim != 1:
        raise ValueError(f"labels must be 1-D (N,), got shape {tuple(labels.shape)}")
    if logits.shape[0] != labels.shape[0] or logits.shape[0] == 0:
        raise ValueError(
            f"logits and labels must have matching non-zero length, "
            f"got {logits.shape[0]} and {labels.shape[0]}"
        )
    if not bool(torch.isfinite(logits).all().item()):
        raise ValueError("logits must contain only finite values")


@dataclass(frozen=True)
class ProbeConfig:
    """Configuration for executing zero-retraining Probes on one Run checkpoint."""

    run_id: str
    target_split: ProbeTargetSplit = "test"
    use_ema: bool = True
    extra_pass_counts: tuple[int, ...] = DEFAULT_EXTRA_PASS_COUNTS
    euler_pass_counts: tuple[int, ...] = DEFAULT_EULER_PASS_COUNTS
    ece_num_bins: int = DEFAULT_ECE_BINS
    batch_size: int = 128
    device: str = "cpu"
    probe_id: str | None = None

    def __post_init__(self) -> None:
        if not self.run_id:
            raise ValueError("run_id must be non-empty")
        _validate_target_split(self.target_split)
        _validate_pass_counts(self.extra_pass_counts, "extra_pass_counts")
        _validate_pass_counts(self.euler_pass_counts, "euler_pass_counts")
        if self.ece_num_bins <= 0:
            raise ValueError(f"ece_num_bins must be positive, got {self.ece_num_bins}")
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {self.batch_size}")
        if not self.device:
            raise ValueError("device must be non-empty")
        if self.probe_id is not None:
            validate_safe_artifact_id(self.probe_id, label="probe_id")

    @property
    def effective_probe_id(self) -> str:
        """Deterministic Probe identifier derived from Run, split, and weight source."""
        if self.probe_id is not None:
            return self.probe_id
        weights_tag = "ema" if self.use_ema else "online"
        return f"{self.run_id}__{self.target_split}__{weights_tag}"

    def to_dict(self) -> dict[str, Any]:
        """Serialize this config into JSON-compatible primitives."""
        return {
            "run_id": self.run_id,
            "target_split": self.target_split,
            "use_ema": self.use_ema,
            "extra_pass_counts": list(self.extra_pass_counts),
            "euler_pass_counts": list(self.euler_pass_counts),
            "ece_num_bins": self.ece_num_bins,
            "batch_size": self.batch_size,
            "device": self.device,
            "probe_id": self.probe_id,
        }


@dataclass(frozen=True)
class EarlyExitPassMetrics:
    """Frozen-head accuracy and cross-entropy loss after one repeated Pass."""

    pass_number: int
    accuracy: float
    loss: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize this record to a JSON-compatible dictionary."""
        return {
            "pass_number": self.pass_number,
            "accuracy": self.accuracy,
            "loss": self.loss,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EarlyExitPassMetrics:
        """Reconstruct EarlyExitPassMetrics from JSON data."""
        return cls(
            pass_number=int(data["pass_number"]),
            accuracy=float(data["accuracy"]),
            loss=float(data["loss"]),
        )


@dataclass(frozen=True)
class TrajectoryMetrics:
    """Repeated-Pass early-exit and residual update geometry metrics."""

    stage3_passes: int
    early_exit: tuple[EarlyExitPassMetrics, ...]
    consecutive_cosines: tuple[float, ...]
    residual_norms: tuple[float, ...]
    straightness: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize this trajectory summary to a JSON-compatible dictionary."""
        return {
            "stage3_passes": self.stage3_passes,
            "early_exit": [entry.to_dict() for entry in self.early_exit],
            "consecutive_cosines": list(self.consecutive_cosines),
            "residual_norms": list(self.residual_norms),
            "straightness": self.straightness,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrajectoryMetrics:
        """Reconstruct TrajectoryMetrics from JSON data."""
        return cls(
            stage3_passes=int(data["stage3_passes"]),
            early_exit=tuple(EarlyExitPassMetrics.from_dict(row) for row in data["early_exit"]),
            consecutive_cosines=tuple(float(val) for val in data["consecutive_cosines"]),
            residual_norms=tuple(float(val) for val in data["residual_norms"]),
            straightness=float(data["straightness"]),
        )


@dataclass(frozen=True)
class PassCountPoint:
    """Target metrics at one test-time Pass count and residual multiplier."""

    passes: int
    residual_multiplier: float
    spatial_policy: SpatialFilterPolicy
    accuracy: float
    loss: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize this curve point to a JSON-compatible dictionary."""
        return {
            "passes": self.passes,
            "residual_multiplier": self.residual_multiplier,
            "spatial_policy": self.spatial_policy,
            "accuracy": self.accuracy,
            "loss": self.loss,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PassCountPoint:
        """Reconstruct PassCountPoint from JSON data."""
        return cls(
            passes=int(data["passes"]),
            residual_multiplier=float(data["residual_multiplier"]),
            spatial_policy=_validate_spatial_policy(str(data["spatial_policy"])),
            accuracy=float(data["accuracy"]),
            loss=float(data["loss"]),
        )


@dataclass(frozen=True)
class CalibrationMetrics:
    """Validation-only temperature scaling NLL and ECE metrics."""

    fitted_temperature: float
    num_bins: int
    val_nll_before: float
    val_nll_after: float
    val_ece_before: float
    val_ece_after: float
    target_nll_before: float
    target_nll_after: float
    target_ece_before: float
    target_ece_after: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize calibration metrics to a JSON-compatible dictionary."""
        return {
            "fitted_temperature": self.fitted_temperature,
            "num_bins": self.num_bins,
            "val_nll_before": self.val_nll_before,
            "val_nll_after": self.val_nll_after,
            "val_ece_before": self.val_ece_before,
            "val_ece_after": self.val_ece_after,
            "target_nll_before": self.target_nll_before,
            "target_nll_after": self.target_nll_after,
            "target_ece_before": self.target_ece_before,
            "target_ece_after": self.target_ece_after,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CalibrationMetrics:
        """Reconstruct CalibrationMetrics from JSON data."""
        return cls(
            fitted_temperature=float(data["fitted_temperature"]),
            num_bins=int(data["num_bins"]),
            val_nll_before=float(data["val_nll_before"]),
            val_nll_after=float(data["val_nll_after"]),
            val_ece_before=float(data["val_ece_before"]),
            val_ece_after=float(data["val_ece_after"]),
            target_nll_before=float(data["target_nll_before"]),
            target_nll_after=float(data["target_nll_after"]),
            target_ece_before=float(data["target_ece_before"]),
            target_ece_after=float(data["target_ece_after"]),
        )


@dataclass(frozen=True)
class PerImagePrediction:
    """Ordered per-image prediction export for paired tests and error grids."""

    index: int
    true_label: int
    predicted_label: int
    calibrated_confidence: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize this prediction record to a JSON-compatible dictionary."""
        return {
            "index": self.index,
            "true_label": self.true_label,
            "predicted_label": self.predicted_label,
            "calibrated_confidence": self.calibrated_confidence,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PerImagePrediction:
        """Reconstruct PerImagePrediction from JSON data."""
        return cls(
            index=int(data["index"]),
            true_label=int(data["true_label"]),
            predicted_label=int(data["predicted_label"]),
            calibrated_confidence=float(data["calibrated_confidence"]),
        )


@dataclass(frozen=True)
class ProbeResult:
    """Structured outcome persisted by the Probe and Analysis seam."""

    probe_id: str
    run_id: str
    dataset: str
    arm: str
    sample_size: int
    seed: int
    residual_scale: ResidualScaleMode
    target_split: ProbeTargetSplit
    use_ema: bool
    stage3_passes: int
    stage3_residual_multiplier: float
    target_accuracy: float
    target_loss: float
    trajectory: TrajectoryMetrics
    extra_pass_curve: tuple[PassCountPoint, ...]
    euler_refinement_curve: tuple[PassCountPoint, ...]
    calibration: CalibrationMetrics
    predictions: tuple[PerImagePrediction, ...]
    wall_seconds: float
    config: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Serialize this result to a JSON-compatible dictionary."""
        return {
            "probe_id": self.probe_id,
            "run_id": self.run_id,
            "dataset": self.dataset,
            "arm": self.arm,
            "sample_size": self.sample_size,
            "seed": self.seed,
            "residual_scale": self.residual_scale,
            "target_split": self.target_split,
            "use_ema": self.use_ema,
            "stage3_passes": self.stage3_passes,
            "stage3_residual_multiplier": self.stage3_residual_multiplier,
            "target_accuracy": self.target_accuracy,
            "target_loss": self.target_loss,
            "trajectory": self.trajectory.to_dict(),
            "extra_pass_curve": [point.to_dict() for point in self.extra_pass_curve],
            "euler_refinement_curve": [point.to_dict() for point in self.euler_refinement_curve],
            "calibration": self.calibration.to_dict(),
            "predictions": [row.to_dict() for row in self.predictions],
            "wall_seconds": self.wall_seconds,
            "config": dict(self.config),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProbeResult:
        """Reconstruct a ProbeResult from a persisted JSON dictionary."""
        residual_scale = validate_residual_scale(cast(ResidualScaleMode, data["residual_scale"]))
        target_split = _validate_target_split(str(data["target_split"]))
        return cls(
            probe_id=str(data["probe_id"]),
            run_id=str(data["run_id"]),
            dataset=str(data["dataset"]),
            arm=str(data["arm"]),
            sample_size=int(data["sample_size"]),
            seed=int(data["seed"]),
            residual_scale=residual_scale,
            target_split=target_split,
            use_ema=bool(data["use_ema"]),
            stage3_passes=int(data["stage3_passes"]),
            stage3_residual_multiplier=float(data["stage3_residual_multiplier"]),
            target_accuracy=float(data["target_accuracy"]),
            target_loss=float(data["target_loss"]),
            trajectory=TrajectoryMetrics.from_dict(data["trajectory"]),
            extra_pass_curve=tuple(
                PassCountPoint.from_dict(row) for row in data["extra_pass_curve"]
            ),
            euler_refinement_curve=tuple(
                PassCountPoint.from_dict(row) for row in data["euler_refinement_curve"]
            ),
            calibration=CalibrationMetrics.from_dict(data["calibration"]),
            predictions=tuple(PerImagePrediction.from_dict(row) for row in data["predictions"]),
            wall_seconds=float(data["wall_seconds"]),
            config=dict(data["config"]),
        )


@torch.no_grad()
def compute_nll_and_ece(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    temperature: float = 1.0,
    num_bins: int = DEFAULT_ECE_BINS,
) -> tuple[float, float]:
    """Compute cross-entropy NLL and equal-width Expected Calibration Error."""
    _validate_logits_and_labels(logits, labels)
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"temperature must be finite and positive, got {temperature!r}")
    if num_bins <= 0:
        raise ValueError(f"num_bins must be positive, got {num_bins}")

    scaled = logits.detach().to(dtype=torch.float64) / float(temperature)
    target = labels.detach().to(dtype=torch.long)
    nll = float(F.cross_entropy(scaled, target, reduction="mean").item())

    probs = F.softmax(scaled, dim=1)
    confidences, predictions = probs.max(dim=1)
    confidences = confidences.clamp(0.0, 1.0)
    correct = (predictions == target).to(dtype=torch.float64)

    edges = torch.linspace(0.0, 1.0, num_bins + 1, dtype=torch.float64, device=scaled.device)
    total = float(target.shape[0])
    ece = 0.0
    for bin_idx in range(num_bins):
        low = edges[bin_idx]
        high = edges[bin_idx + 1]
        if bin_idx == 0:
            in_bin = (confidences >= low) & (confidences <= high)
        else:
            in_bin = (confidences > low) & (confidences <= high)
        count = int(in_bin.sum().item())
        if count == 0:
            continue
        bin_acc = float(correct[in_bin].mean().item())
        bin_conf = float(confidences[in_bin].mean().item())
        ece += (float(count) / total) * abs(bin_acc - bin_conf)

    ece = max(0.0, min(1.0, ece))
    return require_finite("nll", nll), require_finite("ece", ece)


@torch.no_grad()
def fit_temperature(val_logits: torch.Tensor, val_labels: torch.Tensor) -> float:
    """Fit one positive scalar temperature minimizing NLL on validation logits only."""
    _validate_logits_and_labels(val_logits, val_labels)

    z = val_logits.detach().to(dtype=torch.float64)
    y = val_labels.detach().to(dtype=torch.long)
    z_true = z.gather(1, y.unsqueeze(1)).squeeze(1)

    # Parameterize temperature T = exp(log_temp) so inv_temp = exp(-log_temp).
    # Solving score = E[z_true - E_p[z]] = 0 finds the unique convex minimum in inv_temp,
    # and score is monotonically non-decreasing in log_temp (slope = inv_temp * Var_p[z] >= 0).
    def _nll_score_and_slope(log_temp: float) -> tuple[float, float]:
        inv_temp = math.exp(-log_temp)
        probs = F.softmax(inv_temp * z, dim=1)
        expected_z = (probs * z).sum(dim=1)
        score = float((z_true - expected_z).mean().item())
        var_z = (probs * (z - expected_z.unsqueeze(1)).square()).sum(dim=1)
        slope = float((inv_temp * var_z).mean().item())
        return score, slope

    def _nll(temperature: float) -> float:
        return float(F.cross_entropy(z / temperature, y, reduction="mean").item())

    lo = math.log(_MIN_TEMPERATURE)
    hi = math.log(_MAX_TEMPERATURE)
    score_lo, _ = _nll_score_and_slope(lo)
    score_hi, _ = _nll_score_and_slope(hi)

    if abs(score_lo) <= 1e-12 and abs(score_hi) <= 1e-12:
        return 1.0
    if score_lo >= 0.0:
        log_temp = lo
    elif score_hi <= 0.0:
        log_temp = hi
    else:
        log_temp = 0.0
        for _ in range(64):
            score, slope = _nll_score_and_slope(log_temp)
            if abs(score) <= 1e-12 or (hi - lo) <= 1e-12:
                break
            if score < 0.0:
                lo = log_temp
            else:
                hi = log_temp
            if slope > 1e-15:
                candidate = log_temp - score / slope
            else:
                candidate = 0.5 * (lo + hi)
            if not (lo < candidate < hi):
                candidate = 0.5 * (lo + hi)
            log_temp = candidate

    temperature = math.exp(log_temp)
    if _nll(1.0) <= _nll(temperature):
        return 1.0
    return require_finite("fitted_temperature", temperature)


@dataclass(frozen=True)
class _EvalContext:
    model: RepeatedPassProbeable
    batch_size: int
    device: torch.device


def _make_eval_loader(dataset: Dataset[Any], *, batch_size: int) -> DataLoader[Any]:
    count = dataset_len(dataset)
    if count <= 0:
        raise ValueError("evaluation dataset must be non-empty")
    return DataLoader(dataset, batch_size=min(batch_size, count), shuffle=False)


@torch.no_grad()
def _collect_logits(
    ctx: _EvalContext,
    dataset: Dataset[Any],
) -> tuple[torch.Tensor, torch.Tensor]:
    loader = _make_eval_loader(dataset, batch_size=ctx.batch_size)
    logit_chunks: list[torch.Tensor] = []
    label_chunks: list[torch.Tensor] = []
    for images, labels in loader:
        logits = ctx.model(images.to(ctx.device))  # type: ignore[operator]
        logit_chunks.append(logits.detach().cpu().to(dtype=torch.float64))
        label_chunks.append(labels.detach().cpu().to(dtype=torch.long))
    return torch.cat(logit_chunks, dim=0), torch.cat(label_chunks, dim=0)


@torch.no_grad()
def _evaluate_trajectory(
    ctx: _EvalContext,
    dataset: Dataset[Any],
) -> tuple[TrajectoryMetrics, torch.Tensor, torch.Tensor]:
    stage3_passes = ctx.model.repeated_passes
    loader = _make_eval_loader(dataset, batch_size=ctx.batch_size)

    loss_sums = [0.0] * stage3_passes
    correct_counts = [0] * stage3_passes
    residual_norm_sums = [0.0] * stage3_passes
    cosine_sums = [0.0] * max(0, stage3_passes - 1)
    straightness_sum = 0.0
    total_examples = 0

    logit_chunks: list[torch.Tensor] = []
    label_chunks: list[torch.Tensor] = []

    for images, labels in loader:
        images_dev = images.to(ctx.device)
        labels_dev = labels.to(ctx.device, dtype=torch.long)
        traj = ctx.model.forward_with_pass_trajectory(images_dev)
        if len(traj.pass_outputs) != stage3_passes or len(traj.early_exit_logits) != stage3_passes:
            raise ValueError(
                f"expected {stage3_passes} Pass outputs and early-exit logits, "
                f"got {len(traj.pass_outputs)} and {len(traj.early_exit_logits)}"
            )

        prev = traj.entry_features.detach().to(dtype=torch.float64)
        prev_delta: torch.Tensor | None = None
        prev_norm: torch.Tensor | None = None
        path_length = torch.zeros(prev.shape[0], dtype=torch.float64, device=prev.device)

        for pass_idx, (pass_features, pass_logits) in enumerate(
            zip(traj.pass_outputs, traj.early_exit_logits, strict=True)
        ):
            logits_f64 = pass_logits.detach().to(dtype=torch.float64)
            loss_sums[pass_idx] += float(
                F.cross_entropy(logits_f64, labels_dev, reduction="sum").item()
            )
            correct_counts[pass_idx] += int((logits_f64.argmax(dim=1) == labels_dev).sum().item())

            curr = pass_features.detach().to(dtype=torch.float64)
            delta = (curr - prev).flatten(1)
            norm = delta.norm(p=2, dim=1)
            residual_norm_sums[pass_idx] += float(norm.sum().item())
            path_length = path_length + norm

            if prev_delta is not None and prev_norm is not None:
                denom = prev_norm * norm
                dot = (prev_delta * delta).sum(dim=1)
                safe_denom = torch.where(denom > 0.0, denom, torch.ones_like(denom))
                cos = torch.where(denom > 0.0, dot / safe_denom, torch.zeros_like(denom))
                cos = cos.clamp(-1.0, 1.0)
                cosine_sums[pass_idx - 1] += float(cos.sum().item())

            prev = curr
            prev_delta = delta
            prev_norm = norm

        x0 = traj.entry_features.detach().to(dtype=torch.float64)
        net = (prev - x0).flatten(1).norm(p=2, dim=1)
        safe_path = torch.where(path_length > 0.0, path_length, torch.ones_like(path_length))
        straight = torch.where(path_length > 0.0, net / safe_path, torch.zeros_like(path_length))
        straight = straight.clamp(0.0, 1.0)
        straightness_sum += float(straight.sum().item())

        logit_chunks.append(traj.final_logits.detach().cpu().to(dtype=torch.float64))
        label_chunks.append(labels.detach().cpu().to(dtype=torch.long))
        total_examples += int(labels.shape[0])

    denom_total = float(total_examples)
    early_exit = tuple(
        EarlyExitPassMetrics(
            pass_number=pass_idx + 1,
            accuracy=require_finite(
                f"early_exit[{pass_idx}].accuracy",
                float(correct_counts[pass_idx]) / denom_total,
            ),
            loss=require_finite(
                f"early_exit[{pass_idx}].loss",
                loss_sums[pass_idx] / denom_total,
            ),
        )
        for pass_idx in range(stage3_passes)
    )
    consecutive_cosines = tuple(
        max(
            -1.0,
            min(
                1.0,
                require_finite(
                    f"consecutive_cosines[{idx}]",
                    total_cos / denom_total,
                ),
            ),
        )
        for idx, total_cos in enumerate(cosine_sums)
    )
    residual_norms = tuple(
        require_finite(f"residual_norms[{idx}]", total_norm / denom_total)
        for idx, total_norm in enumerate(residual_norm_sums)
    )
    straightness = max(
        0.0,
        min(1.0, require_finite("straightness", straightness_sum / denom_total)),
    )

    metrics = TrajectoryMetrics(
        stage3_passes=stage3_passes,
        early_exit=early_exit,
        consecutive_cosines=consecutive_cosines,
        residual_norms=residual_norms,
        straightness=straightness,
    )
    return metrics, torch.cat(logit_chunks, dim=0), torch.cat(label_chunks, dim=0)


@torch.no_grad()
def _evaluate_pass_setting(
    ctx: _EvalContext,
    dataset: Dataset[Any],
    *,
    passes: int,
    residual_multiplier: float,
    pass_index_mode: PassIndexMode,
    spatial_policy: SpatialFilterPolicy,
) -> PassCountPoint:
    loader = _make_eval_loader(dataset, batch_size=ctx.batch_size)
    total_loss = 0.0
    total_correct = 0
    total_examples = 0

    for images, labels in loader:
        images_dev = images.to(ctx.device)
        labels_dev = labels.to(ctx.device, dtype=torch.long)
        logits = ctx.model.forward_with_pass_override(
            images_dev,
            passes=passes,
            residual_multiplier=residual_multiplier,
            pass_index_mode=pass_index_mode,
        )
        logits_f64 = logits.detach().to(dtype=torch.float64)
        total_loss += float(F.cross_entropy(logits_f64, labels_dev, reduction="sum").item())
        total_correct += int((logits_f64.argmax(dim=1) == labels_dev).sum().item())
        total_examples += int(labels.shape[0])

    denom = float(total_examples)
    return PassCountPoint(
        passes=passes,
        residual_multiplier=require_finite("residual_multiplier", residual_multiplier),
        spatial_policy=spatial_policy,
        accuracy=require_finite("accuracy", float(total_correct) / denom),
        loss=require_finite("loss", total_loss / denom),
    )


def run_probes(
    config: ProbeConfig,
    dataset_adapter: DatasetAdapter,
    store: ArtifactStore,
) -> ProbeResult:
    """Execute zero-retraining mechanistic Probes on a saved Run checkpoint."""
    start_time = time.perf_counter()
    checkpoint = store.load_checkpoint(config.run_id)
    ckpt_cfg = RunConfig(**checkpoint["config"])

    if ckpt_cfg.mode == "pilot" and config.target_split == "test":
        raise ValueError(
            "Cannot probe a validation-only Pilot checkpoint on target_split='test'"
        )

    state_key = "ema_state_dict" if config.use_ema else "model_state_dict"
    if state_key not in checkpoint:
        raise ValueError(f"checkpoint for {config.run_id!r} missing {state_key!r}")

    device = torch.device(config.device)
    model = build_model(
        ckpt_cfg.arm,
        num_classes=ckpt_cfg.num_classes,
        residual_scale=ckpt_cfg.residual_scale,
    )
    model.load_state_dict(checkpoint[state_key])
    model = model.to(device).eval()
    for param in model.parameters():
        param.requires_grad_(False)

    if not isinstance(model, RepeatedPassProbeable):
        raise ValueError(f"Arm {ckpt_cfg.arm!r} does not implement RepeatedPassProbeable")

    ctx = _EvalContext(model=model, batch_size=config.batch_size, device=device)

    load_mode: RunMode = "pilot" if config.target_split == "val" else "sweep"
    splits = dataset_adapter.load_splits(
        sample_size=ckpt_cfg.sample_size,
        seed=ckpt_cfg.seed,
        mode=load_mode,
    )
    if splits.num_classes != ckpt_cfg.num_classes:
        raise ValueError(
            f"dataset num_classes ({splits.num_classes}) does not match "
            f"checkpoint num_classes ({ckpt_cfg.num_classes})"
        )
    if splits.image_size != ckpt_cfg.image_size:
        raise ValueError(
            f"dataset image_size ({splits.image_size}) does not match "
            f"checkpoint image_size ({ckpt_cfg.image_size})"
        )
    if dataset_len(splits.val) <= 0:
        raise ValueError("validation dataset must be non-empty")

    if config.target_split == "val":
        target_dataset = splits.val
    else:
        if splits.test is None:
            raise ValueError("test target_split requires a test split in DatasetSplitBundle")
        target_dataset = splits.test

    trajectory, target_logits, target_labels = _evaluate_trajectory(ctx, target_dataset)
    target_accuracy = trajectory.early_exit[-1].accuracy
    target_loss = trajectory.early_exit[-1].loss

    if config.target_split == "val":
        val_logits, val_labels = target_logits, target_labels
    else:
        val_logits, val_labels = _collect_logits(ctx, splits.val)

    fitted_temperature = fit_temperature(val_logits, val_labels)
    val_nll_before, val_ece_before = compute_nll_and_ece(
        val_logits,
        val_labels,
        temperature=1.0,
        num_bins=config.ece_num_bins,
    )
    val_nll_after, val_ece_after = compute_nll_and_ece(
        val_logits,
        val_labels,
        temperature=fitted_temperature,
        num_bins=config.ece_num_bins,
    )
    target_nll_before, target_ece_before = compute_nll_and_ece(
        target_logits,
        target_labels,
        temperature=1.0,
        num_bins=config.ece_num_bins,
    )
    target_nll_after, target_ece_after = compute_nll_and_ece(
        target_logits,
        target_labels,
        temperature=fitted_temperature,
        num_bins=config.ece_num_bins,
    )
    calibration = CalibrationMetrics(
        fitted_temperature=fitted_temperature,
        num_bins=config.ece_num_bins,
        val_nll_before=val_nll_before,
        val_nll_after=val_nll_after,
        val_ece_before=val_ece_before,
        val_ece_after=val_ece_after,
        target_nll_before=target_nll_before,
        target_nll_after=target_nll_after,
        target_ece_before=target_ece_before,
        target_ece_after=target_ece_after,
    )

    stage3_passes = model.repeated_passes
    stage3_mult = model.repeated_residual_multiplier
    is_per_pass = model.repeated_pass_filter_policy == "per_pass"
    extra_policy: SpatialFilterPolicy = "clamp_last" if is_per_pass else "shared"
    euler_policy: SpatialFilterPolicy = "piecewise_horizon" if is_per_pass else "shared"

    if stage3_passes > 1:
        extra_pass_curve = tuple(
            _evaluate_pass_setting(
                ctx,
                target_dataset,
                passes=pass_count,
                residual_multiplier=stage3_mult,
                pass_index_mode="clamp_last",
                spatial_policy=extra_policy,
            )
            for pass_count in config.extra_pass_counts
        )
        horizon = float(stage3_passes) * stage3_mult
        euler_refinement_curve = tuple(
            _evaluate_pass_setting(
                ctx,
                target_dataset,
                passes=pass_count,
                residual_multiplier=horizon / float(pass_count),
                pass_index_mode="piecewise_horizon",
                spatial_policy=euler_policy,
            )
            for pass_count in config.euler_pass_counts
        )
    else:
        extra_pass_curve = ()
        euler_refinement_curve = ()

    with torch.no_grad():
        calibrated_probs = F.softmax(target_logits / fitted_temperature, dim=1)
        calibrated_confidences, predicted_labels = calibrated_probs.max(dim=1)
    predictions = tuple(
        PerImagePrediction(
            index=idx,
            true_label=int(target_labels[idx].item()),
            predicted_label=int(predicted_labels[idx].item()),
            calibrated_confidence=max(
                0.0,
                min(1.0, float(calibrated_confidences[idx].item())),
            ),
        )
        for idx in range(int(target_labels.shape[0]))
    )

    wall_seconds = time.perf_counter() - start_time
    result = ProbeResult(
        probe_id=config.effective_probe_id,
        run_id=config.run_id,
        dataset=ckpt_cfg.dataset,
        arm=ckpt_cfg.arm,
        sample_size=ckpt_cfg.sample_size,
        seed=ckpt_cfg.seed,
        residual_scale=ckpt_cfg.residual_scale,
        target_split=config.target_split,
        use_ema=config.use_ema,
        stage3_passes=stage3_passes,
        stage3_residual_multiplier=stage3_mult,
        target_accuracy=target_accuracy,
        target_loss=target_loss,
        trajectory=trajectory,
        extra_pass_curve=extra_pass_curve,
        euler_refinement_curve=euler_refinement_curve,
        calibration=calibration,
        predictions=predictions,
        wall_seconds=require_finite("wall_seconds", wall_seconds),
        config=config.to_dict(),
    )
    store.save_probe(result.probe_id, result.to_dict())
    return result
