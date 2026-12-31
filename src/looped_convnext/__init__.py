"""Public API for Looped-convNet."""

from looped_convnext.adapters.local_store import LocalArtifactStore
from looped_convnext.adapters.synthetic_dataset import SyntheticDatasetAdapter
from looped_convnext.models.convnext_v2 import Backbone, adamw_parameter_groups
from looped_convnext.models.registry import build_model, registered_arms
from looped_convnext.runner import resolve_precision_policy, run_experiment
from looped_convnext.types import (
    ArtifactStore,
    DatasetAdapter,
    DatasetSplitBundle,
    PrecisionMode,
    PrecisionPolicy,
    ResolvedPrecision,
    RunConfig,
    RunMode,
    RunResult,
)

__all__ = [
    "ArtifactStore",
    "Backbone",
    "DatasetAdapter",
    "DatasetSplitBundle",
    "LocalArtifactStore",
    "PrecisionMode",
    "PrecisionPolicy",
    "ResolvedPrecision",
    "RunConfig",
    "RunMode",
    "RunResult",
    "SyntheticDatasetAdapter",
    "adamw_parameter_groups",
    "build_model",
    "registered_arms",
    "resolve_precision_policy",
    "run_experiment",
]
