"""Command-line interface for Shard merging, H1/H2/H3 analysis, and defense figures."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from looped_convnext.analysis import (
    DEFAULT_SWEEP_SEEDS,
    VALID_ACCURACY_METRICS,
    AnalysisConfig,
    run_analysis,
)
from looped_convnext.types import VALID_RUN_MODES, normalize_seeds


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


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="looped-analyze",
        description="Merge Shard JSON metrics, evaluate H1/H2/H3, and render defense figures.",
    )
    parser.add_argument("--shard-dirs", nargs="+", type=Path, required=True)
    parser.add_argument("--probe-dirs", nargs="+", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dataset", default="pathmnist")
    parser.add_argument("--mode", choices=VALID_RUN_MODES, default="sweep")
    parser.add_argument("--metric", choices=VALID_ACCURACY_METRICS, default=None)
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
    parser.add_argument("--allow-conflicts", action="store_true")
    parser.add_argument("--no-figures", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments, run analysis across Shard directories, and print JSON output."""
    args = _build_parser().parse_args(argv)
    try:
        expected_arms = (
            _parse_csv_strings(args.arms, field_name="--arms") if args.arms is not None else None
        )
        expected_sample_sizes = (
            _parse_csv_ints(args.sample_sizes, field_name="--sample-sizes")
            if args.sample_sizes is not None
            else None
        )
        expected_seeds = normalize_seeds(_parse_csv_ints(args.seeds, field_name="--seeds"))
        config = AnalysisConfig(
            dataset=args.dataset,
            mode=args.mode,
            metric=args.metric,
            expected_arms=expected_arms,
            expected_sample_sizes=expected_sample_sizes,
            expected_seeds=expected_seeds,
            scarce_sample_size=args.scarce_sample_size,
            full_sample_size=args.full_sample_size,
            h1_threshold_pp=args.h1_threshold_pp,
            confidence_level=args.confidence,
            allow_conflicts=args.allow_conflicts,
        )
        report = run_analysis(
            args.shard_dirs,
            args.output_dir,
            config,
            probe_dirs=args.probe_dirs,
            render_figures=not args.no_figures,
        )
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(report.to_dict(), sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
