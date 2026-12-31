"""Immutable backbone registry keyed by Arm name."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Protocol

from looped_convnext.models.convnext_v2 import Backbone, ConvNeXtV2Backbone
from looped_convnext.types import VALID_RESIDUAL_SCALES, ResidualScaleMode


class ArmBuilder(Protocol):
    """Factory creating a backbone instance for a given class count and Residual Scale."""

    def __call__(
        self,
        *,
        num_classes: int,
        residual_scale: ResidualScaleMode = "1.0",
    ) -> Backbone:
        """Build the Arm backbone."""


@dataclass(frozen=True)
class _ArmSpec:
    stage_widths: tuple[int, int, int]
    stage_depths: tuple[int, int, int]
    stage_passes: tuple[int, int, int]
    stage_spatial_untied: tuple[bool, bool, bool]


def _make_convnext_builder(spec: _ArmSpec) -> ArmBuilder:
    def _build(
        *,
        num_classes: int,
        residual_scale: ResidualScaleMode = "1.0",
    ) -> Backbone:
        return ConvNeXtV2Backbone(
            stage_widths=spec.stage_widths,
            stage_depths=spec.stage_depths,
            stage_passes=spec.stage_passes,
            num_classes=num_classes,
            residual_scale=residual_scale,
            stage_spatial_untied=spec.stage_spatial_untied,
        )

    return _build


_ARM_BUILDERS: Final[Mapping[str, ArmBuilder]] = MappingProxyType(
    {
        "Distinct": _make_convnext_builder(
            _ArmSpec(
                stage_widths=(64, 128, 256),
                stage_depths=(2, 2, 6),
                stage_passes=(1, 1, 1),
                stage_spatial_untied=(False, False, False),
            )
        ),
        "Looped": _make_convnext_builder(
            _ArmSpec(
                stage_widths=(64, 128, 256),
                stage_depths=(2, 2, 1),
                stage_passes=(1, 1, 6),
                stage_spatial_untied=(False, False, False),
            )
        ),
        "Looped-SpatialUntied": _make_convnext_builder(
            _ArmSpec(
                stage_widths=(64, 128, 256),
                stage_depths=(2, 2, 1),
                stage_passes=(1, 1, 6),
                stage_spatial_untied=(False, False, True),
            )
        ),
        "Narrow": _make_convnext_builder(
            _ArmSpec(
                stage_widths=(32, 64, 128),
                stage_depths=(2, 2, 6),
                stage_passes=(1, 1, 1),
                stage_spatial_untied=(False, False, False),
            )
        ),
        "Short": _make_convnext_builder(
            _ArmSpec(
                stage_widths=(64, 128, 256),
                stage_depths=(2, 2, 1),
                stage_passes=(1, 1, 1),
                stage_spatial_untied=(False, False, False),
            )
        ),
    }
)


def registered_arms() -> tuple[str, ...]:
    """Return sorted names of registered Arms."""
    return tuple(sorted(_ARM_BUILDERS))


def build_model(
    arm: str,
    *,
    num_classes: int,
    residual_scale: ResidualScaleMode = "1.0",
) -> Backbone:
    """Construct a backbone instance for a registered Arm."""
    if residual_scale not in VALID_RESIDUAL_SCALES:
        raise ValueError(f"unsupported residual_scale: {residual_scale!r}")
    try:
        builder = _ARM_BUILDERS[arm]
    except KeyError as exc:
        available = ", ".join(registered_arms()) or "<none>"
        raise ValueError(f"Unknown Arm {arm!r}. Registered Arms: {available}") from exc
    return builder(num_classes=num_classes, residual_scale=residual_scale)
