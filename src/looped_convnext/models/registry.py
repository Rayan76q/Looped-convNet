"""Immutable backbone registry keyed by Arm name."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Final, Protocol

from looped_convnext.models.convnext_v2 import Backbone, ConvNeXtV2Backbone, StageSpec
from looped_convnext.types import ResidualScaleMode, validate_residual_scale


class ArmBuilder(Protocol):
    """Factory creating a backbone instance for a given class count and Residual Scale."""

    def __call__(
        self,
        *,
        num_classes: int,
        residual_scale: ResidualScaleMode = "1.0",
    ) -> Backbone:
        """Build the Arm backbone."""


def _make_convnext_builder(stage_specs: tuple[StageSpec, StageSpec, StageSpec]) -> ArmBuilder:
    def _build(
        *,
        num_classes: int,
        residual_scale: ResidualScaleMode = "1.0",
    ) -> Backbone:
        return ConvNeXtV2Backbone(
            stage_specs=stage_specs,
            num_classes=num_classes,
            residual_scale=residual_scale,
        )

    return _build


_ARM_STAGE_SPECS: Final[Mapping[str, tuple[StageSpec, StageSpec, StageSpec]]] = MappingProxyType(
    {
        "Distinct": (StageSpec(64, 2), StageSpec(128, 2), StageSpec(256, 6)),
        "Looped": (StageSpec(64, 2), StageSpec(128, 2), StageSpec(256, 1, passes=6)),
        "Looped-SpatialUntied": (
            StageSpec(64, 2),
            StageSpec(128, 2),
            StageSpec(256, 1, passes=6, spatial_untied=True),
        ),
        "Narrow": (StageSpec(32, 2), StageSpec(64, 2), StageSpec(128, 6)),
        "Short": (StageSpec(64, 2), StageSpec(128, 2), StageSpec(256, 1)),
    }
)

_ARM_BUILDERS: Final[Mapping[str, ArmBuilder]] = MappingProxyType(
    {arm: _make_convnext_builder(specs) for arm, specs in _ARM_STAGE_SPECS.items()}
)


def registered_arms() -> tuple[str, ...]:
    """Return sorted names of registered Arms."""
    return tuple(sorted(_ARM_BUILDERS))


def is_repeated_arm(arm: str) -> bool:
    """Return True if a registered Arm repeats any Stage for more than one Pass."""
    try:
        specs = _ARM_STAGE_SPECS[arm]
    except KeyError as exc:
        available = ", ".join(registered_arms()) or "<none>"
        raise ValueError(f"Unknown Arm {arm!r}. Registered Arms: {available}") from exc
    return any(spec.passes > 1 for spec in specs)


def build_model(
    arm: str,
    *,
    num_classes: int,
    residual_scale: ResidualScaleMode = "1.0",
) -> Backbone:
    """Construct a backbone instance for a registered Arm."""
    validate_residual_scale(residual_scale)
    try:
        builder = _ARM_BUILDERS[arm]
    except KeyError as exc:
        available = ", ".join(registered_arms()) or "<none>"
        raise ValueError(f"Unknown Arm {arm!r}. Registered Arms: {available}") from exc
    return builder(num_classes=num_classes, residual_scale=residual_scale)
