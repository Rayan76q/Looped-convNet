"""Public API for Looped-convNet."""

from looped_convnext.adapters.datasets import CIFAR10Adapter, PathMNISTAdapter
from looped_convnext.adapters.local_store import LocalArtifactStore
from looped_convnext.adapters.subprocess_executor import SubprocessCommandExecutor
from looped_convnext.adapters.synthetic_dataset import SyntheticDatasetAdapter
from looped_convnext.colab_launcher import (
    VALID_COLAB_GPUS,
    ColabCommandError,
    ColabGpu,
    ColabJobLauncher,
    ColabJobSpec,
    FetchResult,
    SessionStatus,
    StatusResult,
    StopResult,
    SubmitResult,
    execute_job_command,
)
from looped_convnext.data_audit import AuditCheckResult, DataAuditReport, audit_dataset
from looped_convnext.models.convnext_v2 import Backbone, PassObserver
from looped_convnext.models.registry import build_model, registered_arms
from looped_convnext.runner import resolve_precision_policy, run_experiment
from looped_convnext.shard_runner import (
    CheckpointRetention,
    GoDecision,
    PilotCandidateResult,
    PilotReport,
    PilotShardConfig,
    ShardRunSummary,
    SweepShardConfig,
    run_pilot_shard,
    run_sweep_shard,
)
from looped_convnext.types import (
    VALID_RESIDUAL_SCALES,
    ArtifactStore,
    CommandExecutor,
    CommandResult,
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
    "CheckpointRetention",
    "ColabCommandError",
    "ColabGpu",
    "ColabJobLauncher",
    "ColabJobSpec",
    "CommandExecutor",
    "CommandResult",
    "DataAuditReport",
    "DatasetAdapter",
    "DatasetSplitBundle",
    "FetchResult",
    "GoDecision",
    "LocalArtifactStore",
    "PassObserver",
    "PathMNISTAdapter",
    "PilotCandidateResult",
    "PilotReport",
    "PilotShardConfig",
    "PrecisionMode",
    "PrecisionPolicy",
    "ResidualScaleMode",
    "ResolvedPrecision",
    "RunConfig",
    "RunMode",
    "RunResult",
    "SessionStatus",
    "ShardRunSummary",
    "StatusResult",
    "StopResult",
    "SubmitResult",
    "SubprocessCommandExecutor",
    "SweepShardConfig",
    "SyntheticDatasetAdapter",
    "VALID_COLAB_GPUS",
    "VALID_RESIDUAL_SCALES",
    "audit_dataset",
    "build_model",
    "execute_job_command",
    "registered_arms",
    "resolve_precision_policy",
    "run_experiment",
    "run_pilot_shard",
    "run_sweep_shard",
]
