"""Standalone pure-PyTorch ConvNeXt V2 backbone adapted from LouisCroix/looped-convnext."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

import torch
import torch.nn as nn
import torch.nn.functional as F

from looped_convnext.types import ResidualScaleMode, validate_residual_scale

PassObserver = Callable[[int, torch.Tensor], None]
PassIndexMode = Literal["clamp_last", "piecewise_horizon"]
PassFilterPolicy = Literal["shared", "per_pass"]


@dataclass(frozen=True)
class PassTrajectory:
    """Intermediate and final outputs from one repeated-Pass forward evaluation."""

    entry_features: torch.Tensor
    pass_outputs: tuple[torch.Tensor, ...]
    early_exit_logits: tuple[torch.Tensor, ...]
    final_logits: torch.Tensor


@runtime_checkable
class RepeatedPassProbeable(Protocol):
    """Architecture-neutral protocol for zero-retraining repeated-Pass probing."""

    @property
    def repeated_passes(self) -> int:
        """Number of configured Passes in the probed repeated block or Stage."""

    @property
    def repeated_residual_multiplier(self) -> float:
        """Residual multiplier applied to each Block in the probed repeated segment."""

    @property
    def repeated_pass_filter_policy(self) -> PassFilterPolicy:
        """Whether spatial filters are shared across Passes or owned per Pass."""

    def forward_with_pass_trajectory(self, inputs: torch.Tensor) -> PassTrajectory:
        """Return entry features, per-Pass states, early-exit logits, and final logits."""

    def forward_with_pass_override(
        self,
        inputs: torch.Tensor,
        *,
        passes: int,
        residual_multiplier: float,
        pass_index_mode: PassIndexMode = "clamp_last",
    ) -> torch.Tensor:
        """Return final logits for a test-time Pass count without cloning intermediates."""


class Backbone(nn.Module):
    """Base class for registered backbones exposing parameter and FLOPs accounting."""

    def forward(
        self,
        inputs: torch.Tensor,
        *,
        on_pass: PassObserver | None = None,
    ) -> torch.Tensor:
        """Compute classification logits and optionally observe repeated Passes."""
        raise NotImplementedError

    def count_parameters(self) -> int:
        """Return total parameters (weights and biases, excluding buffers)."""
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


@dataclass(frozen=True)
class StageSpec:
    """Configuration for one ConvNeXt V2 Stage."""

    width: int
    depth: int
    passes: int = 1
    spatial_untied: bool = False


class ConvNeXtV2BlockBase(nn.Module):
    """Shared channel-mixing MLP and residual path for ConvNeXt V2 Blocks."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width, eps=1e-6)
        self.pwconv1 = nn.Linear(width, 4 * width)
        self.act = nn.GELU()
        self.grn = GlobalResponseNorm(4 * width)
        self.pwconv2 = nn.Linear(4 * width, width)

    def _spatial_conv(
        self,
        inputs: torch.Tensor,
        pass_index: int,
        *,
        pass_index_mode: PassIndexMode | None = None,
        total_passes: int | None = None,
    ) -> torch.Tensor:
        raise NotImplementedError

    def forward(
        self,
        inputs: torch.Tensor,
        *,
        pass_index: int = 0,
        residual_multiplier: float = 1.0,
        pass_index_mode: PassIndexMode | None = None,
        total_passes: int | None = None,
    ) -> torch.Tensor:
        outputs = self._spatial_conv(
            inputs,
            pass_index,
            pass_index_mode=pass_index_mode,
            total_passes=total_passes,
        )
        outputs = outputs.permute(0, 2, 3, 1)
        outputs = self.norm(outputs)
        outputs = self.pwconv1(outputs)
        outputs = self.act(outputs)
        outputs = self.grn(outputs)
        outputs = self.pwconv2(outputs)
        outputs = outputs.permute(0, 3, 1, 2)
        if residual_multiplier == 1.0:
            result: torch.Tensor = inputs + outputs
        else:
            result = inputs + residual_multiplier * outputs
        return result


class ConvNeXtV2Block(ConvNeXtV2BlockBase):
    """Single ConvNeXt V2 residual Block with depthwise spatial conv and GRN MLP."""

    def __init__(self, width: int, kernel_size: int = 7) -> None:
        super().__init__(width)
        padding = kernel_size // 2
        self.dwconv = nn.Conv2d(width, width, kernel_size, padding=padding, groups=width)

    def _spatial_conv(
        self,
        inputs: torch.Tensor,
        pass_index: int,
        *,
        pass_index_mode: PassIndexMode | None = None,
        total_passes: int | None = None,
    ) -> torch.Tensor:
        result: torch.Tensor = self.dwconv(inputs)
        return result


class SpatialUntiedBlock(ConvNeXtV2BlockBase):
    """Spatial-Untied Block with per-Pass depthwise filters and a shared GRN MLP."""

    def __init__(self, width: int, *, passes: int, kernel_size: int = 7) -> None:
        if passes < 1:
            raise ValueError(f"passes must be positive, got {passes}")
        super().__init__(width)
        padding = kernel_size // 2
        self.dwconvs = nn.ModuleList(
            [
                nn.Conv2d(width, width, kernel_size, padding=padding, groups=width)
                for _ in range(passes)
            ]
        )

    def _spatial_conv(
        self,
        inputs: torch.Tensor,
        pass_index: int,
        *,
        pass_index_mode: PassIndexMode | None = None,
        total_passes: int | None = None,
    ) -> torch.Tensor:
        num_filters = len(self.dwconvs)
        if pass_index < 0:
            raise ValueError(f"pass_index must be in [0, {num_filters - 1}], got {pass_index}")
        if pass_index_mode is None:
            if pass_index >= num_filters:
                raise ValueError(f"pass_index must be in [0, {num_filters - 1}], got {pass_index}")
            effective_index = pass_index
        elif pass_index_mode == "clamp_last":
            effective_index = min(pass_index, num_filters - 1)
        elif pass_index_mode == "piecewise_horizon":
            if total_passes is None or total_passes < 1:
                raise ValueError(
                    f"total_passes must be positive for piecewise_horizon, got {total_passes!r}"
                )
            if pass_index >= total_passes:
                raise ValueError(f"pass_index must be in [0, {total_passes - 1}], got {pass_index}")
            effective_index = min((pass_index * num_filters) // total_passes, num_filters - 1)
        else:
            raise ValueError(f"unsupported pass_index_mode: {pass_index_mode!r}")
        result: torch.Tensor = self.dwconvs[effective_index](inputs)
        return result


class RepeatedStage(nn.Module):
    """Execute a Stage's Blocks for a configured number of shared-weight Passes."""

    def __init__(
        self,
        blocks: Sequence[ConvNeXtV2BlockBase],
        passes: int,
        *,
        residual_scale: ResidualScaleMode = "1.0",
    ) -> None:
        super().__init__()
        if len(blocks) < 1:
            raise ValueError("blocks must contain at least one Block")
        if passes < 1:
            raise ValueError(f"passes must be positive, got {passes}")
        validate_residual_scale(residual_scale)
        self.blocks = nn.ModuleList(blocks)
        self.passes = passes
        self.residual_scale = residual_scale
        self.residual_multiplier: float = 1.0 if residual_scale == "1.0" else 1.0 / float(passes)

    def forward(
        self,
        inputs: torch.Tensor,
        *,
        on_pass: PassObserver | None = None,
        passes_override: int | None = None,
        residual_multiplier_override: float | None = None,
        pass_index_mode: PassIndexMode | None = None,
    ) -> torch.Tensor:
        effective_passes = self.passes if passes_override is None else passes_override
        if effective_passes < 1:
            raise ValueError(f"passes must be positive, got {effective_passes}")
        effective_multiplier = (
            self.residual_multiplier
            if residual_multiplier_override is None
            else residual_multiplier_override
        )
        if not math.isfinite(effective_multiplier) or effective_multiplier <= 0.0:
            raise ValueError(
                f"residual_multiplier must be finite and positive, got {effective_multiplier!r}"
            )
        outputs = inputs
        for pass_index in range(effective_passes):
            for block in self.blocks:
                outputs = block(
                    outputs,
                    pass_index=pass_index,
                    residual_multiplier=effective_multiplier,
                    pass_index_mode=pass_index_mode,
                    total_passes=effective_passes,
                )
            if on_pass is not None:
                on_pass(pass_index, outputs.detach().clone())
        return outputs


class ConvNeXtV2Backbone(Backbone):
    """Compact three-Stage ConvNeXt V2 backbone with configurable per-Stage depth and Passes."""

    def __init__(
        self,
        *,
        stage_specs: tuple[StageSpec, StageSpec, StageSpec],
        num_classes: int,
        kernel_size: int = 7,
        residual_scale: ResidualScaleMode = "1.0",
    ) -> None:
        super().__init__()
        validate_residual_scale(residual_scale)
        self.stage_specs = stage_specs
        self.num_classes = num_classes
        self.kernel_size = kernel_size
        self.residual_scale = residual_scale

        w1, w2, w3 = (spec.width for spec in stage_specs)
        self.stem = nn.Sequential(
            nn.Conv2d(3, w1, kernel_size=2, stride=2),
            LayerNorm2d(w1, eps=1e-6),
        )

        stages: list[RepeatedStage] = []
        for spec in stage_specs:
            blocks: list[ConvNeXtV2BlockBase]
            if spec.spatial_untied:
                blocks = [
                    SpatialUntiedBlock(spec.width, passes=spec.passes, kernel_size=kernel_size)
                    for _ in range(spec.depth)
                ]
            else:
                blocks = [
                    ConvNeXtV2Block(spec.width, kernel_size=kernel_size)
                    for _ in range(spec.depth)
                ]
            stages.append(RepeatedStage(blocks, passes=spec.passes, residual_scale=residual_scale))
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

    def _stage3(self) -> RepeatedStage:
        stage3 = self.stages[2]
        assert isinstance(stage3, RepeatedStage)
        return stage3

    def _forward_to_stage3(self, inputs: torch.Tensor) -> torch.Tensor:
        x = self.stem(inputs)
        x = self.stages[0](x)
        x = self.transitions[0](x)
        x = self.stages[1](x)
        out: torch.Tensor = self.transitions[1](x)
        return out

    def _classify_features(self, features: torch.Tensor) -> torch.Tensor:
        pooled = self.pool(features).flatten(1)
        normalized = self.head_norm(pooled)
        logits: torch.Tensor = self.head(normalized)
        return logits

    @property
    def repeated_passes(self) -> int:
        """Number of configured Passes in Stage 3."""
        return self._stage3().passes

    @property
    def repeated_residual_multiplier(self) -> float:
        """Residual multiplier applied to each Block in Stage 3."""
        return self._stage3().residual_multiplier

    @property
    def repeated_pass_filter_policy(self) -> PassFilterPolicy:
        """Whether Stage 3 shares spatial filters across Passes or owns one per Pass."""
        return "per_pass" if self.stage_specs[2].spatial_untied else "shared"

    def forward_with_pass_trajectory(self, inputs: torch.Tensor) -> PassTrajectory:
        """Return Stage 3 entry state, per-Pass states, early-exit logits, and final logits."""
        stage3 = self._stage3()
        stage3_input = self._forward_to_stage3(inputs)
        pass_outputs: list[torch.Tensor] = []

        def _record(_pass_index: int, tensor: torch.Tensor) -> None:
            pass_outputs.append(tensor)

        final_features = stage3(stage3_input, on_pass=_record)
        early_exit_logits = tuple(
            self._classify_features(features) for features in pass_outputs[:-1]
        ) + (self._classify_features(final_features),)
        return PassTrajectory(
            entry_features=stage3_input.detach().clone(),
            pass_outputs=tuple(pass_outputs),
            early_exit_logits=early_exit_logits,
            final_logits=early_exit_logits[-1],
        )

    def forward_with_pass_override(
        self,
        inputs: torch.Tensor,
        *,
        passes: int,
        residual_multiplier: float,
        pass_index_mode: PassIndexMode = "clamp_last",
    ) -> torch.Tensor:
        """Evaluate Stage 3 at a test-time Pass count without cloning intermediate states."""
        stage3 = self._stage3()
        stage3_input = self._forward_to_stage3(inputs)
        final_features = stage3(
            stage3_input,
            on_pass=None,
            passes_override=passes,
            residual_multiplier_override=residual_multiplier,
            pass_index_mode=pass_index_mode,
        )
        return self._classify_features(final_features)

    def forward(
        self,
        inputs: torch.Tensor,
        *,
        on_pass: PassObserver | None = None,
    ) -> torch.Tensor:
        """Compute classification logits and optionally observe Stage 3 Passes."""
        x = self._forward_to_stage3(inputs)
        x = self.stages[2](x, on_pass=on_pass)
        return self._classify_features(x)

    def estimate_flops(self, image_size: int) -> int:
        """Compute exact conv and linear forward FLOPs (2 * MACs) for a square input."""
        if image_size < 4 or image_size % 4 != 0:
            raise ValueError(f"image_size must be a multiple of 4 >= 4, got {image_size}")
        w1, w2, w3 = (spec.width for spec in self.stage_specs)
        d1, d2, d3 = (spec.depth for spec in self.stage_specs)
        p1, p2, p3 = (spec.passes for spec in self.stage_specs)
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
