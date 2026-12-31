"""Command-line interface for Shard merging, H1/H2/H3 analysis, and defense figures."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from looped_convnext._cli_utils import parse_csv_ints, parse_csv_strings
from looped_convnext.adapters.local_store import LocalArtifactStore
from looped_convnext.analysis import (
    DEFAULT_SWEEP_SEEDS,
    VALID_ACCURACY_METRICS,
    AnalysisConfig,
    run_analysis,
)
from looped_convnext.probes import VALID_PROBE_TARGET_SPLITS
from looped_convnext.types import ArtifactStore, normalize_seeds


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="looped-analyze",
        description="Merge Sweep Shard JSON metrics, evaluate H1/H2/H3, and render figures.",
    )
    parser.add_argument("--shard-dirs", nargs="+", type=Path, required=True)
    parser.add_argument("--probe-dirs", nargs="+", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dataset", default="pathmnist")
    parser.add_argument("--metric", choices=VALID_ACCURACY_METRICS, default="ema_test_acc")
    parser.add_argument(
        "--probe-target-split",
        choices=VALID_PROBE_TARGET_SPLITS,
        default="test",
    )
    parser.add_argument(
        "--probe-use-ema",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument("--arms", default=None)
    parser.add_argument("--sample-sizes", default=None)
    parser.add_argument(
        "--seeds",
        default=",".join(str(seed) for seed in DEFAULT_SWEEP_SEEDS),
    )
    parser.add_argument("--scarce-sample-size", type=int, default=None)
    parser.add_argument("--full-sample-size", type=int, default=None)
    parser.add_argument("--h1-threshold-pp", type=float, default=2.0)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--no-figures", action="store_true")
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    shard_stores: Sequence[ArtifactStore] | None = None,
    probe_stores: Sequence[ArtifactStore] | None = None,
    output_store: ArtifactStore | None = None,
) -> int:
    """Parse CLI arguments, run analysis through ArtifactStore adapters, and print JSON."""
    args = _build_parser().parse_args(argv)
    try:
        expected_arms = (
            parse_csv_strings(args.arms, field_name="--arms") if args.arms is not None else None
        )
        expected_sample_sizes = (
            parse_csv_ints(args.sample_sizes, field_name="--sample-sizes")
            if args.sample_sizes is not None
            else None
        )
        expected_seeds = normalize_seeds(parse_csv_ints(args.seeds, field_name="--seeds"))
        config = AnalysisConfig(
            dataset=args.dataset,
            metric=args.metric,
            probe_target_split=args.probe_target_split,
            probe_use_ema=args.probe_use_ema,
            expected_arms=expected_arms,
            expected_sample_sizes=expected_sample_sizes,
            expected_seeds=expected_seeds,
            scarce_sample_size=args.scarce_sample_size,
            full_sample_size=args.full_sample_size,
            h1_threshold_pp=args.h1_threshold_pp,
            confidence_level=args.confidence,
        )
        active_shards: Sequence[ArtifactStore] = (
            shard_stores
            if shard_stores is not None
            else [LocalArtifactStore(root=path) for path in args.shard_dirs]
        )
        active_probes: Sequence[ArtifactStore] | None = (
            probe_stores
            if probe_stores is not None
            else (
                [LocalArtifactStore(root=path) for path in args.probe_dirs]
                if args.probe_dirs is not None
                else None
            )
        )
        active_output: ArtifactStore = (
            output_store if output_store is not None else LocalArtifactStore(root=args.output_dir)
        )
        report = run_analysis(
            active_shards,
            active_output,
            config,
            probe_stores=active_probes,
            render_figures=not args.no_figures,
        )
    except (ValueError, FileNotFoundError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(report.to_dict(), sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
