"""Immutable backbone registry keyed by Arm name."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Final, Protocol

from looped_convnext.models.convnext_v2 import Backbone, ConvNeXtV2Backbone


class ArmBuilder(Protocol):
    """Factory creating a backbone instance for a given class count."""

    def __call__(self, *, num_classes: int) -> Backbone:
        """Build the Arm backbone."""


def _build_distinct(*, num_classes: int) -> Backbone:
    return ConvNeXtV2Backbone(
        stage_widths=(64, 128, 256),
        stage_depths=(2, 2, 6),
        stage_passes=(1, 1, 1),
        num_classes=num_classes,
    )


_ARM_BUILDERS: Final[Mapping[str, ArmBuilder]] = MappingProxyType(
    {
        "Distinct": _build_distinct,
    }
)


def registered_arms() -> tuple[str, ...]:
    """Return sorted names of registered Arms."""
    return tuple(sorted(_ARM_BUILDERS))


def build_model(arm: str, *, num_classes: int) -> Backbone:
    """Construct a backbone instance for a registered Arm."""
    try:
        builder = _ARM_BUILDERS[arm]
    except KeyError as exc:
        available = ", ".join(registered_arms()) or "<none>"
        raise ValueError(f"Unknown Arm {arm!r}. Registered Arms: {available}") from exc
    return builder(num_classes=num_classes)
