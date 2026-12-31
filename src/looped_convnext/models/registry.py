"""Backbone registry keyed by Arm name."""

from __future__ import annotations

from collections.abc import Callable

from looped_convnext.models.convnext_v2 import Backbone, ConvNeXtV2Backbone

ModelBuilder = Callable[[int, float], Backbone]

_ARM_REGISTRY: dict[str, ModelBuilder] = {}


def register_arm(name: str, builder: ModelBuilder) -> None:
    """Register a model builder for an Arm name."""
    _ARM_REGISTRY[name] = builder


def registered_arms() -> tuple[str, ...]:
    """Return sorted names of currently registered Arms."""
    return tuple(sorted(_ARM_REGISTRY))


def build_model(arm: str, *, num_classes: int, drop_path_rate: float = 0.0) -> Backbone:
    """Construct a backbone instance for a registered Arm."""
    try:
        builder = _ARM_REGISTRY[arm]
    except KeyError as exc:
        available = ", ".join(registered_arms()) or "<none>"
        raise ValueError(f"Unknown Arm {arm!r}. Registered Arms: {available}") from exc
    return builder(num_classes, drop_path_rate)


def _build_distinct(num_classes: int, drop_path_rate: float) -> Backbone:
    return ConvNeXtV2Backbone(
        stage_widths=(64, 128, 256),
        stage_depths=(2, 2, 6),
        stage_passes=(1, 1, 1),
        num_classes=num_classes,
        drop_path_rate=drop_path_rate,
    )


register_arm("Distinct", _build_distinct)
