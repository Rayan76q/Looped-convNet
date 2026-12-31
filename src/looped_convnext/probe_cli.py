"""Command-line interface for running zero-retraining mechanistic Probes."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from looped_convnext.adapters.datasets import CIFAR10Adapter, PathMNISTAdapter
from looped_convnext.adapters.local_store import LocalArtifactStore
from looped_convnext.adapters.synthetic_dataset import SyntheticDatasetAdapter
from looped_convnext.probes import (
    DEFAULT_ECE_BINS,
    DEFAULT_EULER_PASS_COUNTS,
    DEFAULT_EXTRA_PASS_COUNTS,
    VALID_PROBE_TARGET_SPLITS,
    ProbeConfig,
    ProbeTargetSplit,
    run_probes,
)
from looped_convnext.types import ArtifactStore, DatasetAdapter, RunConfig


def _format_counts(counts: tuple[int, ...]) -> str:
    return ",".join(str(count) for count in counts)


def _parse_pass_counts(raw: str, *, flag_name: str) -> tuple[int, ...]:
    stripped = raw.strip()
    if not stripped:
        return ()
    counts: list[int] = []
    for token in stripped.split(","):
        piece = token.strip()
        if not piece:
            raise ValueError(f"{flag_name} contains an empty entry: {raw!r}")
        try:
            value = int(piece)
        except ValueError as exc:
            raise ValueError(f"{flag_name} entries must be positive integers: {raw!r}") from exc
        if value < 1:
            raise ValueError(f"{flag_name} entries must be positive integers: {raw!r}")
        counts.append(value)
    return tuple(counts)


def _load_run_config(store: ArtifactStore, run_id: str) -> RunConfig:
    if store.has_metrics(run_id):
        metrics = store.load_metrics(run_id)
        return RunConfig(**metrics["config"])
    checkpoint = store.load_checkpoint(run_id)
    return RunConfig(**checkpoint["config"])


def _build_dataset_adapter(
    dataset_name: str,
    *,
    data_dir: Path | None,
    ckpt_cfg: RunConfig,
) -> DatasetAdapter:
    if dataset_name == "synthetic":
        return SyntheticDatasetAdapter(
            image_size=ckpt_cfg.image_size,
            num_classes=ckpt_cfg.num_classes,
            train_pool_size=max(ckpt_cfg.sample_size, 32),
            val_size=max(min(ckpt_cfg.batch_size, 16), 4),
            test_size=max(min(ckpt_cfg.batch_size, 16), 4),
        )
    if dataset_name == "pathmnist":
        if data_dir is None:
            raise ValueError("--data-dir is required when --dataset is 'pathmnist'")
        return PathMNISTAdapter(root=data_dir, download=False)
    if dataset_name == "cifar10":
        if data_dir is None:
            raise ValueError("--data-dir is required when --dataset is 'cifar10'")
        return CIFAR10Adapter(root=data_dir, download=False)
    raise ValueError(f"unsupported dataset: {dataset_name!r}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="looped-probe",
        description="Evaluate zero-retraining mechanistic Probes on a trained Run checkpoint.",
    )
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--dataset",
        choices=["synthetic", "pathmnist", "cifar10"],
        default=None,
    )
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument(
        "--target-split",
        choices=VALID_PROBE_TARGET_SPLITS,
        default=None,
    )
    parser.add_argument(
        "--extra-passes",
        default=_format_counts(DEFAULT_EXTRA_PASS_COUNTS),
    )
    parser.add_argument(
        "--euler-passes",
        default=_format_counts(DEFAULT_EULER_PASS_COUNTS),
    )
    parser.add_argument("--ece-bins", type=int, default=DEFAULT_ECE_BINS)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--use-ema",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--probe-id", default=None)
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    dataset_adapter: DatasetAdapter | None = None,
    store: ArtifactStore | None = None,
) -> int:
    """Parse CLI arguments, execute Probes through the seam, and print JSON output."""
    args = _build_parser().parse_args(argv)
    active_store: ArtifactStore = (
        store if store is not None else LocalArtifactStore(root=args.output_dir)
    )
    try:
        extra_pass_counts = _parse_pass_counts(args.extra_passes, flag_name="--extra-passes")
        euler_pass_counts = _parse_pass_counts(args.euler_passes, flag_name="--euler-passes")
        ckpt_cfg = _load_run_config(active_store, args.run_id)
        if args.dataset is not None and args.dataset != ckpt_cfg.dataset:
            raise ValueError(
                f"--dataset {args.dataset!r} does not match checkpoint dataset "
                f"{ckpt_cfg.dataset!r}"
            )
        target_split: ProbeTargetSplit = (
            args.target_split
            if args.target_split is not None
            else ("val" if ckpt_cfg.mode == "pilot" else "test")
        )
        config = ProbeConfig(
            run_id=args.run_id,
            target_split=target_split,
            use_ema=args.use_ema,
            extra_pass_counts=extra_pass_counts,
            euler_pass_counts=euler_pass_counts,
            ece_num_bins=args.ece_bins,
            batch_size=args.batch_size,
            device=args.device,
            probe_id=args.probe_id,
        )
        active_adapter = (
            dataset_adapter
            if dataset_adapter is not None
            else _build_dataset_adapter(
                ckpt_cfg.dataset,
                data_dir=args.data_dir,
                ckpt_cfg=ckpt_cfg,
            )
        )
        result = run_probes(config, active_adapter, active_store)
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(result.to_dict(), sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
