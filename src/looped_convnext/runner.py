"""Experiment Runner executing fixed-Step training, EMA tracking, and evaluation."""

from __future__ import annotations

import copy
import math
import random
import time
from collections.abc import Iterator
from contextlib import nullcontext
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from looped_convnext.models.convnext_v2 import Backbone
from looped_convnext.models.registry import build_model
from looped_convnext.types import (
    VALID_PRECISION_MODES,
    ArtifactStore,
    DatasetAdapter,
    NonFiniteMetricError,
    PrecisionMode,
    PrecisionPolicy,
    ResolvedPrecision,
    RunConfig,
    RunResult,
    dataset_len,
    require_finite,
)

_NO_DECAY_LEAF_NAMES: frozenset[str] = frozenset({"bias", "gamma", "beta"})


def adamw_parameter_groups(model: nn.Module, weight_decay: float) -> list[dict[str, Any]]:
    """Split model parameters into decay and no_decay groups for AdamW.

    Places 1-D parameters, biases, and GRN gamma/beta parameters into no_decay.
    """
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        leaf_name = name.rsplit(".", 1)[-1]
        if param.ndim == 1 or leaf_name in _NO_DECAY_LEAF_NAMES:
            no_decay.append(param)
        else:
            decay.append(param)
    groups: list[dict[str, Any]] = []
    if decay:
        groups.append({"params": decay, "weight_decay": weight_decay})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    return groups


def resolve_precision_policy(
    precision: PrecisionMode,
    device: str,
    *,
    bf16_supported: bool | None = None,
) -> PrecisionPolicy:
    """Resolve mixed-precision dtype and GradScaler usage for a target device."""
    if precision not in VALID_PRECISION_MODES:
        raise ValueError(f"unsupported precision mode: {precision!r}")

    device_type = torch.device(device).type
    if device_type == "cpu":
        if precision in ("auto", "fp32"):
            return PrecisionPolicy(resolved_precision="fp32", use_grad_scaler=False)
        raise ValueError(f"Precision {precision!r} is not supported on CPU")

    if device_type == "cuda":
        # By default PyTorch counts emulated bf16, which cuDNN cannot convolve with on a T4.
        has_bf16 = (
            torch.cuda.is_bf16_supported(including_emulation=False)
            if bf16_supported is None
            else bf16_supported
        )
        if precision == "auto":
            if has_bf16:
                return PrecisionPolicy(resolved_precision="bf16", use_grad_scaler=False)
            return PrecisionPolicy(resolved_precision="fp16", use_grad_scaler=True)
        if precision == "fp32":
            return PrecisionPolicy(resolved_precision="fp32", use_grad_scaler=False)
        if precision == "fp16":
            return PrecisionPolicy(resolved_precision="fp16", use_grad_scaler=True)
        if not has_bf16:
            raise ValueError("bf16 requested on a CUDA device without native bf16 support")
        return PrecisionPolicy(resolved_precision="bf16", use_grad_scaler=False)

    raise ValueError(f"Unsupported device type {device_type!r} for device {device!r}")


class ModelEma:
    """Exponential moving average shadow copy of a model."""

    def __init__(self, model: Backbone, decay: float) -> None:
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for param in self.shadow.parameters():
            param.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: Backbone) -> None:
        for ema_param, param in zip(self.shadow.parameters(), model.parameters(), strict=True):
            if ema_param.dtype.is_floating_point:
                ema_param.mul_(self.decay).add_(param.detach(), alpha=1.0 - self.decay)
            else:
                ema_param.copy_(param.detach())
        for ema_buf, buf in zip(self.shadow.buffers(), model.buffers(), strict=True):
            ema_buf.copy_(buf.detach())


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _cosine_lr_multiplier(step: int, total_steps: int, warmup_steps: int) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    decay_steps = max(1, total_steps - warmup_steps)
    progress = min(1.0, float(step - warmup_steps) / float(decay_steps))
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def _autocast_context(device: torch.device, precision: ResolvedPrecision) -> Any:
    if precision == "fp16":
        return torch.amp.autocast(device_type=device.type, dtype=torch.float16)
    if precision == "bf16":
        return torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16)
    return nullcontext()


def _infinite_batches(
    dataset: Dataset[Any],
    *,
    batch_size: int,
    seed: int,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    effective_batch = min(batch_size, dataset_len(dataset))
    if effective_batch <= 0:
        raise ValueError("training dataset must be non-empty")
    generator = torch.Generator().manual_seed(seed)
    loader: DataLoader[Any] = DataLoader(
        dataset,
        batch_size=effective_batch,
        shuffle=True,
        drop_last=False,
        generator=generator,
    )
    while True:
        yield from loader


_require_finite = require_finite
__all__ = [
    "ModelEma",
    "NonFiniteMetricError",
    "adamw_parameter_groups",
    "resolve_precision_policy",
    "run_experiment",
]


@torch.no_grad()
def _evaluate(
    model: Backbone,
    dataset: Dataset[Any],
    *,
    batch_size: int,
    device: torch.device,
    precision: ResolvedPrecision,
) -> tuple[float, float]:
    model.eval()
    loader: DataLoader[Any] = DataLoader(
        dataset,
        batch_size=min(batch_size, dataset_len(dataset)),
        shuffle=False,
    )
    criterion = nn.CrossEntropyLoss(reduction="sum")
    total_loss = 0.0
    total_correct = 0
    total_examples = 0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        with _autocast_context(device, precision):
            logits = model(images)
            loss = criterion(logits, labels)
        total_loss += float(loss.item())
        total_correct += int((logits.argmax(dim=1) == labels).sum().item())
        total_examples += int(labels.shape[0])
    if total_examples == 0:
        raise ValueError("evaluation dataset must be non-empty")
    return total_loss / total_examples, total_correct / total_examples


def run_experiment(
    config: RunConfig,
    dataset_adapter: DatasetAdapter,
    store: ArtifactStore,
) -> RunResult:
    """Execute one fixed-Step Run through the Experiment Runner seam."""
    start_time = time.perf_counter()
    _seed_everything(config.seed)

    device = torch.device(config.device)
    policy = resolve_precision_policy(config.precision, config.device)

    splits = dataset_adapter.load_splits(
        sample_size=config.sample_size,
        seed=config.seed,
        mode=config.mode,
    )
    if splits.num_classes != config.num_classes:
        raise ValueError(
            f"dataset num_classes ({splits.num_classes}) does not match "
            f"config.num_classes ({config.num_classes})"
        )
    if splits.image_size != config.image_size:
        raise ValueError(
            f"dataset image_size ({splits.image_size}) does not match "
            f"config.image_size ({config.image_size})"
        )
    if config.mode == "sweep" and splits.test is None:
        raise ValueError("Sweep mode requires a test split in DatasetSplitBundle")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model = build_model(
        config.arm,
        num_classes=config.num_classes,
        residual_scale=config.residual_scale,
    ).to(device)
    param_count = model.count_parameters()
    flops_per_image = model.estimate_flops(config.image_size)

    ema = ModelEma(model, decay=config.ema_decay)
    param_groups = adamw_parameter_groups(model, weight_decay=config.weight_decay)
    optimizer = torch.optim.AdamW(param_groups, lr=config.lr)
    scaler = torch.amp.GradScaler(device.type, enabled=policy.use_grad_scaler)
    criterion = nn.CrossEntropyLoss()

    batch_stream = _infinite_batches(
        splits.train,
        batch_size=config.batch_size,
        seed=config.seed,
    )
    warmup_steps = config.effective_warmup_steps
    final_train_loss = 0.0
    model.train()
    for step in range(config.steps):
        lr_mult = _cosine_lr_multiplier(step, config.steps, warmup_steps)
        for group in optimizer.param_groups:
            group["lr"] = config.lr * lr_mult

        images, labels = next(batch_stream)
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        with _autocast_context(device, policy.resolved_precision):
            logits = model(images)
            loss = criterion(logits, labels)

        if policy.use_grad_scaler:
            scale_before = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= scale_before:
                ema.update(model)
        else:
            loss.backward()
            optimizer.step()
            ema.update(model)
        final_train_loss = float(loss.item())

    final_train_loss = _require_finite("final_train_loss", final_train_loss)
    val_loss, val_acc = _evaluate(
        model,
        splits.val,
        batch_size=config.batch_size,
        device=device,
        precision=policy.resolved_precision,
    )
    ema_val_loss, ema_val_acc = _evaluate(
        ema.shadow,
        splits.val,
        batch_size=config.batch_size,
        device=device,
        precision=policy.resolved_precision,
    )
    val_loss = _require_finite("val_loss", val_loss)
    ema_val_loss = _require_finite("ema_val_loss", ema_val_loss)

    test_loss: float | None = None
    test_acc: float | None = None
    ema_test_loss: float | None = None
    ema_test_acc: float | None = None
    if config.mode == "sweep":
        assert splits.test is not None
        test_loss, test_acc = _evaluate(
            model,
            splits.test,
            batch_size=config.batch_size,
            device=device,
            precision=policy.resolved_precision,
        )
        ema_test_loss, ema_test_acc = _evaluate(
            ema.shadow,
            splits.test,
            batch_size=config.batch_size,
            device=device,
            precision=policy.resolved_precision,
        )
        test_loss = _require_finite("test_loss", test_loss)
        ema_test_loss = _require_finite("ema_test_loss", ema_test_loss)

    peak_vram_mb: float | None = None
    if device.type == "cuda":
        peak_vram_mb = _require_finite(
            "peak_vram_mb",
            float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0),
        )

    wall_seconds = time.perf_counter() - start_time
    result = RunResult(
        run_id=config.run_id,
        dataset=config.dataset,
        arm=config.arm,
        sample_size=config.sample_size,
        seed=config.seed,
        mode=config.mode,
        steps_completed=config.steps,
        param_count=param_count,
        flops_per_image=flops_per_image,
        resolved_precision=policy.resolved_precision,
        use_grad_scaler=policy.use_grad_scaler,
        final_train_loss=final_train_loss,
        val_loss=val_loss,
        val_acc=val_acc,
        ema_val_loss=ema_val_loss,
        ema_val_acc=ema_val_acc,
        test_loss=test_loss,
        test_acc=test_acc,
        ema_test_loss=ema_test_loss,
        ema_test_acc=ema_test_acc,
        wall_seconds=wall_seconds,
        config=config.to_dict(),
        peak_vram_mb=peak_vram_mb,
    )

    store.save_checkpoint(
        result.run_id,
        {
            "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "ema_state_dict": {k: v.detach().cpu() for k, v in ema.shadow.state_dict().items()},
            "config": config.to_dict(),
        },
    )
    store.save_metrics(result.run_id, result.to_dict())
    return result
