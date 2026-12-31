"""Public API for Looped-convNet."""

from looped_convnext.adapters.datasets import CIFAR10Adapter, PathMNISTAdapter
from looped_convnext.adapters.local_store import LocalArtifactStore
from looped_convnext.adapters.synthetic_dataset import SyntheticDatasetAdapter
from looped_convnext.data_audit import AuditCheckResult, DataAuditReport, audit_dataset
from looped_convnext.models.convnext_v2 import Backbone, PassObserver
from looped_convnext.models.registry import build_model, registered_arms
from looped_convnext.runner import resolve_precision_policy, run_experiment
from looped_convnext.types import (
    VALID_RESIDUAL_SCALES,
    ArtifactStore,
    DatasetAdapter,
    DatasetSplitBundle,
    PrecisionMode,
    PrecisionPolicy,
    ResidualScaleMode,
    ResolvedPrecision,
    RunConfig,
    RunMode,
    RunResult,
)

__all__ = [
    "ArtifactStore",
    "AuditCheckResult",
    "Backbone",
    "CIFAR10Adapter",
    "DataAuditReport",
    "DatasetAdapter",
    "DatasetSplitBundle",
    "LocalArtifactStore",
    "PassObserver",
    "PathMNISTAdapter",
    "PrecisionMode",
    "PrecisionPolicy",
    "ResidualScaleMode",
    "ResolvedPrecision",
    "RunConfig",
    "RunMode",
    "RunResult",
    "SyntheticDatasetAdapter",
    "VALID_RESIDUAL_SCALES",
    "audit_dataset",
    "build_model",
    "registered_arms",
    "resolve_precision_policy",
    "run_experiment",
]
