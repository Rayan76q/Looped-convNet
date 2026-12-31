"""Standalone pure-PyTorch ConvNeXt V2 backbone adapted from LouisCroix/looped-convnext."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class Backbone(nn.Module):
    """Base class for registered backbones exposing parameter and FLOPs accounting."""

    def count_parameters(self) -> int:
        """Return the total number of trainable and buffer-free parameters."""
        return sum(param.numel() for param in self.parameters())

    def estimate_flops(self, image_size: int) -> int:
        """Return forward FLOPs per image (conv and linear 2 * MACs)."""
        raise NotImplementedError


class LayerNorm2d(nn.Module):
    """Channel-last LayerNorm over NCHW feature maps."""

    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        permuted = inputs.permute(0, 2, 3, 1)
        normalized = F.layer_norm(permuted, (permuted.shape[-1],), self.weight, self.bias, self.eps)
        return normalized.permute(0, 3, 1, 2)


def drop_path(inputs: torch.Tensor, prob: float, training: bool) -> torch.Tensor:
    """Apply per-sample stochastic depth during training."""
    if prob == 0.0 or not training:
        return inputs
    keep_prob = 1.0 - prob
    shape = (inputs.shape[0],) + (1,) * (inputs.ndim - 1)
    mask = inputs.new_empty(shape).bernoulli_(keep_prob)
    if keep_prob > 0.0:
        mask.div_(keep_prob)
    return inputs * mask


class GlobalResponseNorm(nn.Module):
    """ConvNeXt V2 Global Response Normalization for NHWC activations."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, 1, 1, dim))
        self.beta = nn.Parameter(torch.zeros(1, 1, 1, dim))
        self.eps = eps

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        response = torch.norm(inputs, p=2, dim=(1, 2), keepdim=True)
        normalized = response / (response.mean(dim=-1, keepdim=True) + self.eps)
        output: torch.Tensor = self.gamma * (inputs * normalized) + self.beta + inputs
        return output


class ConvNeXtV2Block(nn.Module):
    """Single ConvNeXt V2 residual Block with depthwise spatial conv and GRN MLP."""

    def __init__(self, width: int, kernel_size: int = 7) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.dwconv = nn.Conv2d(width, width, kernel_size, padding=padding, groups=width)
        self.norm = nn.LayerNorm(width, eps=1e-6)
        self.pwconv1 = nn.Linear(width, 4 * width)
        self.act = nn.GELU()
        self.grn = GlobalResponseNorm(4 * width)
        self.pwconv2 = nn.Linear(4 * width, width)

    def forward(self, inputs: torch.Tensor, drop_path_prob: float = 0.0) -> torch.Tensor:
        outputs = self.dwconv(inputs)
        outputs = outputs.permute(0, 2, 3, 1)
        outputs = self.norm(outputs)
        outputs = self.pwconv1(outputs)
        outputs = self.act(outputs)
        outputs = self.grn(outputs)
        outputs = self.pwconv2(outputs)
        outputs = outputs.permute(0, 3, 1, 2)
        outputs = drop_path(outputs, drop_path_prob, self.training)
        return inputs + outputs


class RepeatedStage(nn.Module):
    """Execute a Stage's Blocks for a configured number of shared-weight Passes."""

    def __init__(
        self,
        blocks: Sequence[ConvNeXtV2Block],
        passes: int,
        drop_path_probs: Sequence[float] | None = None,
    ) -> None:
        super().__init__()
        if len(blocks) < 1:
            raise ValueError("blocks must contain at least one Block")
        if passes < 1:
            raise ValueError(f"passes must be positive, got {passes}")
        self.blocks = nn.ModuleList(blocks)
        self.passes = passes
        applications = len(blocks) * passes
        if drop_path_probs is None:
            self.drop_path_probs: tuple[float, ...] = (0.0,) * applications
        else:
            probs = tuple(float(value) for value in drop_path_probs)
            if len(probs) != applications:
                raise ValueError(
                    f"expected {applications} drop_path_probs, got {len(probs)}"
                )
            self.drop_path_probs = probs

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        outputs = inputs
        app_idx = 0
        for _ in range(self.passes):
            for block in self.blocks:
                outputs = block(outputs, drop_path_prob=self.drop_path_probs[app_idx])
                app_idx += 1
        return outputs


class ConvNeXtV2Backbone(Backbone):
    """Compact three-Stage ConvNeXt V2 backbone with configurable per-Stage depth and Passes."""

    def __init__(
        self,
        *,
        stage_widths: tuple[int, int, int],
        stage_depths: tuple[int, int, int],
        stage_passes: tuple[int, int, int],
        num_classes: int,
        drop_path_rate: float = 0.0,
        kernel_size: int = 7,
    ) -> None:
        super().__init__()
        if not 0.0 <= drop_path_rate < 1.0:
            raise ValueError(f"drop_path_rate must be in [0, 1), got {drop_path_rate}")
        self.stage_widths = stage_widths
        self.stage_depths = stage_depths
        self.stage_passes = stage_passes
        self.num_classes = num_classes
        self.kernel_size = kernel_size

        total_applications = sum(d * p for d, p in zip(stage_depths, stage_passes, strict=True))
        if total_applications <= 1:
            drop_rates: list[float] = [0.0] * total_applications
        else:
            drop_rates = [
                drop_path_rate * idx / (total_applications - 1)
                for idx in range(total_applications)
            ]

        w1, w2, w3 = stage_widths
        self.stem = nn.Sequential(
            nn.Conv2d(3, w1, kernel_size=2, stride=2),
            LayerNorm2d(w1, eps=1e-6),
        )

        stages: list[RepeatedStage] = []
        offset = 0
        for width, depth, passes in zip(stage_widths, stage_depths, stage_passes, strict=True):
            applications = depth * passes
            stage_probs = drop_rates[offset : offset + applications]
            offset += applications
            blocks = [ConvNeXtV2Block(width, kernel_size=kernel_size) for _ in range(depth)]
            stages.append(RepeatedStage(blocks, passes=passes, drop_path_probs=stage_probs))
        self.stages = nn.ModuleList(stages)

        self.transitions = nn.ModuleList(
            [
                nn.Sequential(
                    LayerNorm2d(w1, eps=1e-6),
                    nn.Conv2d(w1, w2, kernel_size=2, stride=2),
                ),
                nn.Sequential(
                    LayerNorm2d(w2, eps=1e-6),
                    nn.Conv2d(w2, w3, kernel_size=1, stride=1),
                ),
            ]
        )

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.head_norm = nn.LayerNorm(w3, eps=1e-6)
        self.head = nn.Linear(w3, num_classes)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = self.stem(inputs)
        x = self.stages[0](x)
        x = self.transitions[0](x)
        x = self.stages[1](x)
        x = self.transitions[1](x)
        x = self.stages[2](x)
        x = self.pool(x).flatten(1)
        x = self.head_norm(x)
        logits: torch.Tensor = self.head(x)
        return logits

    def estimate_flops(self, image_size: int) -> int:
        """Compute exact conv and linear forward FLOPs (2 * MACs) for a square input."""
        if image_size < 4 or image_size % 4 != 0:
            raise ValueError(f"image_size must be a multiple of 4 >= 4, got {image_size}")
        w1, w2, w3 = self.stage_widths
        d1, d2, d3 = self.stage_depths
        p1, p2, p3 = self.stage_passes
        k = self.kernel_size

        h1 = image_size // 2
        h2 = h1 // 2
        h3 = h2

        def block_flops(width: int, height: int) -> int:
            spatial = height * height
            dw = 2 * spatial * width * k * k
            pw1 = 2 * spatial * width * (4 * width)
            pw2 = 2 * spatial * (4 * width) * width
            return dw + pw1 + pw2

        stem_flops = 2 * h1 * h1 * 3 * w1 * (2 * 2)
        ds12_flops = 2 * h2 * h2 * w1 * w2 * (2 * 2)
        ds23_flops = 2 * h3 * h3 * w2 * w3 * (1 * 1)
        head_flops = 2 * w3 * self.num_classes

        return (
            stem_flops
            + d1 * p1 * block_flops(w1, h1)
            + ds12_flops
            + d2 * p2 * block_flops(w2, h2)
            + ds23_flops
            + d3 * p3 * block_flops(w3, h3)
            + head_flops
        )


def adamw_parameter_groups(model: nn.Module, weight_decay: float) -> list[dict[str, Any]]:
    """Split model parameters into decay and no_decay groups for AdamW.

    Places 1-D parameters, biases, and GRN gamma/beta parameters into no_decay.
    """
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim == 1 or name.endswith((".bias", ".gamma", ".beta")):
            no_decay.append(param)
        else:
            decay.append(param)
    if not decay or not no_decay:
        raise ValueError("expected both decay and no_decay AdamW parameter groups")
    return [
        {"params": decay, "weight_decay": weight_decay, "group_name": "decay"},
        {"params": no_decay, "weight_decay": 0.0, "group_name": "no_decay"},
    ]
