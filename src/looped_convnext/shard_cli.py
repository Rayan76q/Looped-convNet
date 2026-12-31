"""Command-line entrypoint for executing resumable Pilot and Sweep Shards."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from looped_convnext.adapters.datasets import CIFAR10Adapter, PathMNISTAdapter
from looped_convnext.adapters.local_store import LocalArtifactStore
from looped_convnext.adapters.synthetic_dataset import SyntheticDatasetAdapter
from looped_convnext.colab_launcher import parse_seed_shard
from looped_convnext.shard_runner import (
    DEFAULT_PILOT_LRS,
    DEFAULT_PILOT_RESIDUAL_SCALES,
    DEFAULT_SWEEP_ARMS,
    VALID_CHECKPOINT_RETENTIONS,
    CheckpointRetention,
    PilotShardConfig,
    SweepShardConfig,
    run_pilot_shard,
    run_sweep_shard,
)
from looped_convnext.types import (
    VALID_PRECISION_MODES,
    VALID_RESIDUAL_SCALES,
    VALID_RUN_MODES,
    ArtifactStore,
    DatasetAdapter,
    PrecisionMode,
    ResidualScaleMode,
    RunMode,
)


def _parse_csv_strings(raw: str, *, field_name: str) -> tuple[str, ...]:
    if not raw or not raw.strip():
        raise ValueError(f"{field_name} must be non-empty")
    parts = [part.strip() for part in raw.split(",")]
    if any(not part for part in parts):
        raise ValueError(f"{field_name} contains an empty entry: {raw!r}")
    return tuple(parts)


def _parse_csv_ints(raw: str, *, field_name: str) -> tuple[int, ...]:
    parts = _parse_csv_strings(raw, field_name=field_name)
    values: list[int] = []
    for part in parts:
        try:
            values.append(int(part))
        except ValueError as exc:
            raise ValueError(f"{field_name} entries must be integers, got {part!r}") from exc
    return tuple(values)


def _parse_csv_floats(raw: str, *, field_name: str) -> tuple[float, ...]:
    parts = _parse_csv_strings(raw, field_name=field_name)
    values: list[float] = []
    for part in parts:
        try:
            values.append(float(part))
        except ValueError as exc:
            raise ValueError(f"{field_name} entries must be floats, got {part!r}") from exc
    return tuple(values)


def _parse_lr_per_arm(raw: str) -> dict[str, float]:
    parts = _parse_csv_strings(raw, field_name="lr_per_arm")
    mapping: dict[str, float] = {}
    for part in parts:
        if "=" not in part:
            raise ValueError(f"lr_per_arm entries must use Arm=LR syntax, got {part!r}")
        arm_raw, lr_raw = part.split("=", 1)
        arm = arm_raw.strip()
        if not arm:
            raise ValueError(f"lr_per_arm entry is missing Arm name: {part!r}")
        if arm in mapping:
            raise ValueError(f"lr_per_arm contains duplicate Arm {arm!r}")
        try:
            mapping[arm] = float(lr_raw.strip())
        except ValueError as exc:
            raise ValueError(
                f"lr_per_arm value for {arm!r} must be a float, got {lr_raw!r}"
            ) from exc
    return mapping


def _parse_csv_residual_scales(raw: str) -> tuple[ResidualScaleMode, ...]:
    parts = _parse_csv_strings(raw, field_name="pilot_residual_scales")
    scales: list[ResidualScaleMode] = []
    for part in parts:
        if part not in VALID_RESIDUAL_SCALES:
            raise ValueError(f"unsupported residual_scale: {part!r}")
        scales.append(part)
    return tuple(scales)


def _build_default_dataset_adapter(
    *,
    dataset: str,
    data_dir: Path | None,
    output_dir: Path,
    download: bool,
    image_size: int,
    num_classes: int,
    sample_sizes: tuple[int, ...],
) -> DatasetAdapter:
    resolved_data_dir = data_dir if data_dir is not None else output_dir / "data"
    if dataset == "pathmnist":
        return PathMNISTAdapter(resolved_data_dir, download=download)
    if dataset == "cifar10":
        return CIFAR10Adapter(resolved_data_dir, download=download)
    if dataset == "synthetic":
        return SyntheticDatasetAdapter(
            image_size=image_size,
            num_classes=num_classes,
            train_pool_size=max(max(sample_sizes), 32),
            val_size=max(min(max(sample_sizes), 16), 4),
            test_size=max(min(max(sample_sizes), 16), 4),
        )
    raise ValueError(f"unsupported dataset: {dataset!r}")


def _resolve_dataset_adapter(
    *,
    dataset_adapter: DatasetAdapter | None,
    args: argparse.Namespace,
    image_size: int | None,
    num_classes: int | None,
    sample_sizes: tuple[int, ...] | None,
) -> DatasetAdapter:
    if dataset_adapter is not None:
        return dataset_adapter
    assert sample_sizes is not None
    assert image_size is not None
    assert num_classes is not None
    return _build_default_dataset_adapter(
        dataset=args.dataset,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        download=args.download,
        image_size=image_size,
        num_classes=num_classes,
        sample_sizes=sample_sizes,
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="looped-shard",
        description="Execute a resumable Pilot or Sweep Shard.",
    )
    parser.add_argument(
        "--dataset",
        choices=("pathmnist", "cifar10", "synthetic"),
        default="pathmnist",
    )
    parser.add_argument("--mode", choices=VALID_RUN_MODES, default="sweep")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--precision",
        choices=VALID_PRECISION_MODES,
        default="auto",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument(
        "--download",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--arms", default=None)
    parser.add_argument("--sample-sizes", default=None)
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lr-per-arm", default=None)
    parser.add_argument(
        "--residual-scale",
        choices=VALID_RESIDUAL_SCALES,
        default="1.0",
    )
    parser.add_argument("--pilot-lrs", default=None)
    parser.add_argument("--pilot-residual-scales", default=None)
    parser.add_argument("--projected-sweep-runs", type=int, default=None)
    parser.add_argument("--max-estimated-sweep-hours", type=float, default=24.0)
    parser.add_argument("--max-vram-mb", type=float, default=15_000.0)
    parser.add_argument("--min-val-acc", type=float, default=None)
    parser.add_argument("--report-name", default=None)
    parser.add_argument(
        "--checkpoint-retention",
        choices=VALID_CHECKPOINT_RETENTIONS,
        default=None,
    )
    parser.add_argument("--probe-sample-sizes", default=None)
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--num-classes", type=int, default=None)
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    dataset_adapter: DatasetAdapter | None = None,
    store: ArtifactStore | None = None,
) -> int:
    """Parse CLI arguments, execute a Pilot or Sweep Shard, and print JSON output."""
    args = _build_parser().parse_args(argv)
    payload: dict[str, Any]
    try:
        mode: RunMode = args.mode
        precision: PrecisionMode = args.precision
        residual_scale: ResidualScaleMode = args.residual_scale
        seeds = parse_seed_shard(args.seeds)
        arms = (
            _parse_csv_strings(args.arms, field_name="arms")
            if args.arms is not None
            else DEFAULT_SWEEP_ARMS
        )
        sample_sizes = (
            _parse_csv_ints(args.sample_sizes, field_name="sample_sizes")
            if args.sample_sizes is not None
            else None
        )
        probe_sample_sizes = (
            _parse_csv_ints(args.probe_sample_sizes, field_name="probe_sample_sizes")
            if args.probe_sample_sizes is not None
            else None
        )
        active_store: ArtifactStore = (
            store if store is not None else LocalArtifactStore(root=args.output_dir)
        )

        if mode == "pilot":
            pilot_retention: CheckpointRetention = (
                args.checkpoint_retention if args.checkpoint_retention is not None else "none"
            )
            pilot_lrs = (
                _parse_csv_floats(args.pilot_lrs, field_name="pilot_lrs")
                if args.pilot_lrs is not None
                else DEFAULT_PILOT_LRS
            )
            pilot_scales = (
                _parse_csv_residual_scales(args.pilot_residual_scales)
                if args.pilot_residual_scales is not None
                else DEFAULT_PILOT_RESIDUAL_SCALES
            )
            pilot_cfg = PilotShardConfig(
                dataset=args.dataset,
                seeds=seeds,
                arms=arms,
                sample_sizes=sample_sizes,
                lrs=pilot_lrs,
                residual_scales=pilot_scales,
                steps=args.steps,
                batch_size=args.batch_size,
                image_size=args.image_size,
                num_classes=args.num_classes,
                precision=precision,
                device=args.device,
                resume=args.resume,
                checkpoint_retention=pilot_retention,
                probe_sample_sizes=probe_sample_sizes,
                projected_sweep_runs=args.projected_sweep_runs,
                max_estimated_sweep_hours=args.max_estimated_sweep_hours,
                max_vram_mb=args.max_vram_mb,
                min_val_acc=args.min_val_acc,
                report_name=args.report_name,
            )
            active_adapter = _resolve_dataset_adapter(
                dataset_adapter=dataset_adapter,
                args=args,
                image_size=pilot_cfg.image_size,
                num_classes=pilot_cfg.num_classes,
                sample_sizes=pilot_cfg.sample_sizes,
            )
            payload = run_pilot_shard(pilot_cfg, active_adapter, active_store).to_dict()
        else:
            sweep_retention: CheckpointRetention = (
                args.checkpoint_retention
                if args.checkpoint_retention is not None
                else "probe_targets"
            )
            lr_per_arm = (
                _parse_lr_per_arm(args.lr_per_arm) if args.lr_per_arm is not None else None
            )
            sweep_cfg = SweepShardConfig(
                dataset=args.dataset,
                seeds=seeds,
                arms=arms,
                sample_sizes=sample_sizes,
                steps=args.steps,
                batch_size=args.batch_size,
                image_size=args.image_size,
                num_classes=args.num_classes,
                lr=args.lr,
                lr_per_arm=lr_per_arm,
                precision=precision,
                residual_scale=residual_scale,
                device=args.device,
                resume=args.resume,
                checkpoint_retention=sweep_retention,
                probe_sample_sizes=probe_sample_sizes,
                report_name=args.report_name,
            )
            active_adapter = _resolve_dataset_adapter(
                dataset_adapter=dataset_adapter,
                args=args,
                image_size=sweep_cfg.image_size,
                num_classes=sweep_cfg.num_classes,
                sample_sizes=sweep_cfg.sample_sizes,
            )
            payload = run_sweep_shard(sweep_cfg, active_adapter, active_store).to_dict()
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
