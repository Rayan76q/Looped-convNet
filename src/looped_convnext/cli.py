"""Command-line entrypoint for executing a single Looped-convNet Run."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from looped_convnext.adapters.local_store import LocalArtifactStore
from looped_convnext.adapters.synthetic_dataset import SyntheticDatasetAdapter
from looped_convnext.runner import run_experiment
from looped_convnext.types import PrecisionMode, RunConfig, RunMode


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="looped-run",
        description="Execute one controlled ConvNeXt V2 training and evaluation Run.",
    )
    parser.add_argument("--dataset", choices=["synthetic"], default="synthetic")
    parser.add_argument("--arm", default="Distinct")
    parser.add_argument("--sample-size", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--num-classes", type=int, default=9)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--drop-path-rate", type=float, default=0.0)
    parser.add_argument("--mode", choices=["pilot", "sweep"], default="sweep")
    parser.add_argument("--precision", choices=["auto", "fp32", "fp16", "bf16"], default="auto")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments, run one experiment through the seam, and print JSON summary."""
    args = _build_parser().parse_args(argv)
    mode: RunMode = args.mode
    precision: PrecisionMode = args.precision

    config = RunConfig(
        dataset=args.dataset,
        arm=args.arm,
        sample_size=args.sample_size,
        seed=args.seed,
        steps=args.steps,
        batch_size=args.batch_size,
        image_size=args.image_size,
        num_classes=args.num_classes,
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        ema_decay=args.ema_decay,
        drop_path_rate=args.drop_path_rate,
        mode=mode,
        precision=precision,
        device=args.device,
    )
    dataset_adapter = SyntheticDatasetAdapter(
        image_size=config.image_size,
        num_classes=config.num_classes,
        train_pool_size=max(config.sample_size, 32),
        val_size=max(min(config.batch_size, 16), 4),
        test_size=max(min(config.batch_size, 16), 4),
    )
    store = LocalArtifactStore(root=args.output_dir)
    result = run_experiment(config, dataset_adapter, store)
    print(json.dumps(result.to_dict(), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
