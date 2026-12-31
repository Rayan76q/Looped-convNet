"""Standalone pure-PyTorch ConvNeXt V2 backbone adapted from LouisCroix/looped-convnext."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from looped_convnext.types import VALID_RESIDUAL_SCALES, ResidualScaleMode

PassObserver = Callable[[int, torch.Tensor], None]


class Backbone(nn.Module):
    """Base class for registered backbones exposing parameter and FLOPs accounting."""

    def forward(
        self,
        inputs: torch.Tensor,
        *,
        on_pass: PassObserver | None = None,
    ) -> torch.Tensor:
        """Compute classification logits and optionally observe Stage 3 Passes."""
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


class _ConvNeXtV2MlpBase(nn.Module):
    """Shared channel-mixing MLP and residual addition for ConvNeXt V2 Blocks."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width, eps=1e-6)
        self.pwconv1 = nn.Linear(width, 4 * width)
        self.act = nn.GELU()
        self.grn = GlobalResponseNorm(4 * width)
        self.pwconv2 = nn.Linear(4 * width, width)

    def _residual_add(
        self,
        inputs: torch.Tensor,
        spatial: torch.Tensor,
        residual_scale: float,
    ) -> torch.Tensor:
        outputs = spatial.permute(0, 2, 3, 1)
        outputs = self.norm(outputs)
        outputs = self.pwconv1(outputs)
        outputs = self.act(outputs)
        outputs = self.grn(outputs)
        outputs = self.pwconv2(outputs)
        outputs = outputs.permute(0, 3, 1, 2)
        if residual_scale == 1.0:
            result: torch.Tensor = inputs + outputs
        else:
            result = inputs + residual_scale * outputs
        return result

    def forward(
        self,
        inputs: torch.Tensor,
        *,
        pass_index: int = 0,
        residual_scale: float = 1.0,
    ) -> torch.Tensor:
        raise NotImplementedError


class ConvNeXtV2Block(_ConvNeXtV2MlpBase):
    """Single ConvNeXt V2 residual Block with depthwise spatial conv and GRN MLP."""

    def __init__(self, width: int, kernel_size: int = 7) -> None:
        super().__init__(width)
        padding = kernel_size // 2
        self.dwconv = nn.Conv2d(width, width, kernel_size, padding=padding, groups=width)

    def forward(
        self,
        inputs: torch.Tensor,
        *,
        pass_index: int = 0,
        residual_scale: float = 1.0,
    ) -> torch.Tensor:
        return self._residual_add(inputs, self.dwconv(inputs), residual_scale)


class SpatialUntiedBlock(_ConvNeXtV2MlpBase):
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

    def forward(
        self,
        inputs: torch.Tensor,
        *,
        pass_index: int = 0,
        residual_scale: float = 1.0,
    ) -> torch.Tensor:
        if not 0 <= pass_index < len(self.dwconvs):
            raise ValueError(
                f"pass_index must be in [0, {len(self.dwconvs) - 1}], got {pass_index}"
            )
        return self._residual_add(inputs, self.dwconvs[pass_index](inputs), residual_scale)


class RepeatedStage(nn.Module):
    """Execute a Stage's Blocks for a configured number of shared-weight Passes."""

    def __init__(
        self,
        blocks: Sequence[_ConvNeXtV2MlpBase],
        passes: int,
        *,
        residual_scale: ResidualScaleMode = "1.0",
    ) -> None:
        super().__init__()
        if len(blocks) < 1:
            raise ValueError("blocks must contain at least one Block")
        if passes < 1:
            raise ValueError(f"passes must be positive, got {passes}")
        if residual_scale not in VALID_RESIDUAL_SCALES:
            raise ValueError(f"unsupported residual_scale: {residual_scale!r}")
        self.blocks = nn.ModuleList(blocks)
        self.passes = passes
        self.residual_scale = residual_scale
        self.effective_residual_scale = 1.0 if residual_scale == "1.0" else 1.0 / float(passes)

    def forward(
        self,
        inputs: torch.Tensor,
        *,
        on_pass: PassObserver | None = None,
    ) -> torch.Tensor:
        outputs = inputs
        for pass_index in range(self.passes):
            for block in self.blocks:
                outputs = block(
                    outputs,
                    pass_index=pass_index,
                    residual_scale=self.effective_residual_scale,
                )
            if on_pass is not None:
                on_pass(pass_index, outputs.detach().clone())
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
        kernel_size: int = 7,
        residual_scale: ResidualScaleMode = "1.0",
        stage_spatial_untied: tuple[bool, bool, bool] = (False, False, False),
    ) -> None:
        super().__init__()
        if residual_scale not in VALID_RESIDUAL_SCALES:
            raise ValueError(f"unsupported residual_scale: {residual_scale!r}")
        self.stage_widths = stage_widths
        self.stage_depths = stage_depths
        self.stage_passes = stage_passes
        self.num_classes = num_classes
        self.kernel_size = kernel_size
        self.residual_scale = residual_scale
        self.stage_spatial_untied = stage_spatial_untied

        w1, w2, w3 = stage_widths
        self.stem = nn.Sequential(
            nn.Conv2d(3, w1, kernel_size=2, stride=2),
            LayerNorm2d(w1, eps=1e-6),
        )

        stages: list[RepeatedStage] = []
        for width, depth, passes, spatial_untied in zip(
            stage_widths,
            stage_depths,
            stage_passes,
            stage_spatial_untied,
            strict=True,
        ):
            blocks: list[_ConvNeXtV2MlpBase]
            if spatial_untied:
                blocks = [
                    SpatialUntiedBlock(width, passes=passes, kernel_size=kernel_size)
                    for _ in range(depth)
                ]
            else:
                blocks = [ConvNeXtV2Block(width, kernel_size=kernel_size) for _ in range(depth)]
            stages.append(RepeatedStage(blocks, passes=passes, residual_scale=residual_scale))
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

    def forward(
        self,
        inputs: torch.Tensor,
        *,
        on_pass: PassObserver | None = None,
    ) -> torch.Tensor:
        x = self.stem(inputs)
        x = self.stages[0](x)
        x = self.transitions[0](x)
        x = self.stages[1](x)
        x = self.transitions[1](x)
        x = self.stages[2](x, on_pass=on_pass)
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
