"""Command-line interface for launching and managing Looped-convNet Colab Jobs."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from looped_convnext.adapters.subprocess_executor import SubprocessCommandExecutor
from looped_convnext.colab_launcher import (
    DEFAULT_COLAB_GPU,
    DEFAULT_DRIVE_MOUNT_PATH,
    DEFAULT_DRIVE_OUTPUT_DIR,
    DEFAULT_REMOTE_REPO_DIR,
    DEFAULT_REPO_URL,
    VALID_COLAB_GPUS,
    VALID_COLAB_PRESETS,
    ColabCommandError,
    ColabGpu,
    ColabJobLauncher,
    ColabJobSpec,
    ColabPresetName,
    build_preset_job_spec,
    parse_seed_shard,
)
from looped_convnext.types import (
    VALID_PRECISION_MODES,
    VALID_RUN_MODES,
    CommandExecutor,
    PrecisionMode,
    RunMode,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="looped-colab",
        description="Launch and manage Looped-convNet Colab Jobs via google-colab-cli.",
    )
    parser.add_argument("--colab-bin", default="colab")
    subparsers = parser.add_subparsers(dest="subcommand", required=True)

    submit_parser = subparsers.add_parser(
        "submit",
        help="Provision a Colab session, mount Google Drive, and launch a Shard.",
    )
    submit_parser.add_argument(
        "--preset",
        choices=VALID_COLAB_PRESETS,
        default=None,
    )
    submit_parser.add_argument("--dataset", default=None)
    submit_parser.add_argument("--mode", choices=VALID_RUN_MODES, default=None)
    submit_parser.add_argument("--seeds", default=None)
    submit_parser.add_argument(
        "--gpu",
        choices=VALID_COLAB_GPUS,
        default=None,
    )
    submit_parser.add_argument("--session", default=None)
    submit_parser.add_argument("--drive-mount-path", default=DEFAULT_DRIVE_MOUNT_PATH)
    submit_parser.add_argument("--drive-output-dir", default=DEFAULT_DRIVE_OUTPUT_DIR)
    submit_parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    submit_parser.add_argument(
        "--precision",
        choices=VALID_PRECISION_MODES,
        default="auto",
    )
    submit_parser.add_argument("--repo-url", default=DEFAULT_REPO_URL)
    submit_parser.add_argument("--git-ref", default="main")
    submit_parser.add_argument("--remote-repo-dir", default=DEFAULT_REMOTE_REPO_DIR)
    submit_parser.add_argument("--extra-arg", action="append", default=[])

    status_parser = subparsers.add_parser(
        "status",
        help="Inspect active Colab session status.",
    )
    status_parser.add_argument("--session", default=None)

    fetch_parser = subparsers.add_parser(
        "fetch",
        help="Download lightweight JSON metrics from Google Drive.",
    )
    fetch_parser.add_argument("--session", required=True)
    fetch_parser.add_argument("--drive-output-dir", default=DEFAULT_DRIVE_OUTPUT_DIR)
    fetch_parser.add_argument("--local-dir", type=Path, required=True)

    stop_parser = subparsers.add_parser(
        "stop",
        help="Stop one Colab session or all active sessions.",
    )
    stop_group = stop_parser.add_mutually_exclusive_group()
    stop_group.add_argument("--session", default=None)
    stop_group.add_argument("--all", dest="stop_all", action="store_true")

    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    executor: CommandExecutor | None = None,
) -> int:
    """Parse CLI arguments, dispatch to ColabJobLauncher, and print JSON output."""
    args = _build_parser().parse_args(argv)
    active_executor: CommandExecutor = (
        executor if executor is not None else SubprocessCommandExecutor()
    )
    launcher = ColabJobLauncher(active_executor, colab_bin=args.colab_bin)

    payload: dict[str, Any]
    try:
        if args.subcommand == "submit":
            precision: PrecisionMode = args.precision
            seeds = parse_seed_shard(args.seeds) if args.seeds is not None else None
            mode_override: RunMode | None = args.mode
            gpu_override: ColabGpu | None = args.gpu
            if args.preset is not None:
                preset_name: ColabPresetName = args.preset
                spec = build_preset_job_spec(
                    preset_name,
                    dataset=args.dataset,
                    mode=mode_override,
                    seeds=seeds,
                    gpu=gpu_override,
                    drive_mount_path=args.drive_mount_path,
                    drive_output_dir=args.drive_output_dir,
                    resume=args.resume,
                    precision=precision,
                    session_name=args.session,
                    repo_url=args.repo_url,
                    git_ref=args.git_ref,
                    remote_repo_dir=args.remote_repo_dir,
                    extra_args=tuple(args.extra_arg),
                )
            else:
                spec = ColabJobSpec(
                    dataset=args.dataset if args.dataset is not None else "pathmnist",
                    mode=mode_override if mode_override is not None else "sweep",
                    seeds=seeds if seeds is not None else (0, 1, 2),
                    gpu=gpu_override if gpu_override is not None else DEFAULT_COLAB_GPU,
                    drive_mount_path=args.drive_mount_path,
                    drive_output_dir=args.drive_output_dir,
                    resume=args.resume if args.resume is not None else True,
                    precision=precision,
                    session_name=args.session,
                    repo_url=args.repo_url,
                    git_ref=args.git_ref,
                    remote_repo_dir=args.remote_repo_dir,
                    extra_args=tuple(args.extra_arg),
                )
            payload = launcher.submit(spec).to_dict()
        elif args.subcommand == "status":
            payload = launcher.status(args.session).to_dict()
        elif args.subcommand == "fetch":
            payload = launcher.fetch(
                session_name=args.session,
                drive_output_dir=args.drive_output_dir,
                local_dir=args.local_dir,
            ).to_dict()
        elif args.subcommand == "stop":
            payload = launcher.stop(
                session_name=args.session,
                stop_all=args.stop_all,
            ).to_dict()
        else:
            raise ValueError(f"unsupported subcommand: {args.subcommand!r}")
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except ColabCommandError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
