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
from looped_convnext.colab_launcher import parse_seed_shard
from looped_convnext.probes import (
    DEFAULT_ECE_BINS,
    DEFAULT_EULER_PASS_COUNTS,
    DEFAULT_EXTRA_PASS_COUNTS,
    VALID_PROBE_TARGET_SPLITS,
    ProbeConfig,
    ProbeTargetSplit,
    run_probes,
)
from looped_convnext.types import ArtifactStore, DatasetAdapter, RunConfig, RunResult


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
    output_dir: Path,
    download: bool,
    ckpt_cfg: RunConfig,
) -> DatasetAdapter:
    resolved_data_dir = data_dir if data_dir is not None else output_dir / "data"
    if dataset_name == "synthetic":
        return SyntheticDatasetAdapter(
            image_size=ckpt_cfg.image_size,
            num_classes=ckpt_cfg.num_classes,
            train_pool_size=max(ckpt_cfg.sample_size, 32),
            val_size=max(min(ckpt_cfg.batch_size, 16), 4),
            test_size=max(min(ckpt_cfg.batch_size, 16), 4),
        )
    if dataset_name == "pathmnist":
        return PathMNISTAdapter(root=resolved_data_dir, download=download)
    if dataset_name == "cifar10":
        return CIFAR10Adapter(root=resolved_data_dir, download=download)
    raise ValueError(f"unsupported dataset: {dataset_name!r}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="looped-probe",
        description="Evaluate zero-retraining mechanistic Probes on trained Run checkpoints.",
    )
    target_group = parser.add_mutually_exclusive_group(required=True)
    target_group.add_argument("--run-id")
    target_group.add_argument("--all-checkpoints", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--dataset",
        choices=["synthetic", "pathmnist", "cifar10"],
        default=None,
    )
    parser.add_argument("--seeds", default=None)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument(
        "--download",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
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


def _has_valid_probe(store: ArtifactStore, probe_id: str) -> bool:
    try:
        payload = store.load_probe(probe_id)
    except (FileNotFoundError, OSError, ValueError):
        return False
    return isinstance(payload, dict) and payload.get("probe_id") == probe_id


def _discover_checkpoint_runs(
    store: ArtifactStore,
    *,
    dataset: str | None,
    seed_filter: set[int] | None,
    target_split: ProbeTargetSplit,
) -> list[RunResult]:
    matched: list[RunResult] = []
    seen_ids: set[str] = set()
    for record in store.list_metrics_records():
        try:
            run = RunResult.from_dict(record.payload)
        except (TypeError, KeyError, ValueError):
            continue
        if run.run_id in seen_ids:
            continue
        seen_ids.add(run.run_id)
        if dataset is not None and run.dataset != dataset:
            continue
        if seed_filter is not None and run.seed not in seed_filter:
            continue
        if target_split == "test" and run.mode != "sweep":
            continue
        if not store.has_checkpoint(run.run_id):
            continue
        matched.append(run)
    matched.sort(key=lambda r: (r.dataset, r.sample_size, r.arm, r.seed, r.run_id))
    return matched


def _run_batch_probes(
    args: argparse.Namespace,
    *,
    active_store: ArtifactStore,
    dataset_adapter: DatasetAdapter | None,
    extra_pass_counts: tuple[int, ...],
    euler_pass_counts: tuple[int, ...],
) -> dict[str, object]:
    if args.probe_id is not None:
        raise ValueError("--probe-id cannot be used with --all-checkpoints")
    target_split: ProbeTargetSplit = args.target_split if args.target_split is not None else "test"
    seed_filter = set(parse_seed_shard(args.seeds)) if args.seeds is not None else None
    runs = _discover_checkpoint_runs(
        active_store,
        dataset=args.dataset,
        seed_filter=seed_filter,
        target_split=target_split,
    )
    if not runs:
        raise FileNotFoundError("no matching checkpoints found to probe")

    executed_ids: list[str] = []
    skipped_ids: list[str] = []
    for run in runs:
        config = ProbeConfig(
            run_id=run.run_id,
            target_split=target_split,
            use_ema=args.use_ema,
            extra_pass_counts=extra_pass_counts,
            euler_pass_counts=euler_pass_counts,
            ece_num_bins=args.ece_bins,
            batch_size=args.batch_size,
            device=args.device,
        )
        if args.resume and _has_valid_probe(active_store, config.effective_probe_id):
            skipped_ids.append(config.effective_probe_id)
            continue
        ckpt_cfg = RunConfig(**run.config)
        active_adapter = (
            dataset_adapter
            if dataset_adapter is not None
            else _build_dataset_adapter(
                ckpt_cfg.dataset,
                data_dir=args.data_dir,
                output_dir=args.output_dir,
                download=args.download,
                ckpt_cfg=ckpt_cfg,
            )
        )
        result = run_probes(config, active_adapter, active_store)
        executed_ids.append(result.probe_id)

    return {
        "dataset": args.dataset,
        "target_split": target_split,
        "use_ema": args.use_ema,
        "executed_probe_ids": executed_ids,
        "skipped_probe_ids": skipped_ids,
    }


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
        if args.all_checkpoints:
            payload = _run_batch_probes(
                args,
                active_store=active_store,
                dataset_adapter=dataset_adapter,
                extra_pass_counts=extra_pass_counts,
                euler_pass_counts=euler_pass_counts,
            )
        else:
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
                    output_dir=args.output_dir,
                    download=args.download,
                    ckpt_cfg=ckpt_cfg,
                )
            )
            payload = run_probes(config, active_adapter, active_store).to_dict()
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(payload, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
