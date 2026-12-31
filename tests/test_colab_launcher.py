"""Seam tests for the hybrid Colab Job Launcher."""

from __future__ import annotations

import ast
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import pytest

from looped_convnext.adapters.subprocess_executor import SubprocessCommandExecutor
from looped_convnext.colab_cli import main as colab_cli_main
from looped_convnext.colab_launcher import (
    VALID_COLAB_PRESETS,
    ColabCommandError,
    ColabGpu,
    ColabJobLauncher,
    ColabJobSpec,
    ColabPresetName,
    build_preset_job_spec,
)
from looped_convnext.types import CommandResult


@dataclass(frozen=True)
class RecordedCommand:
    """One command captured by FakeCommandExecutor."""

    args: tuple[str, ...]
    input_text: str | None
    cwd: str | None
    stream_output: bool


CommandResponder = Callable[[tuple[str, ...], str | None], CommandResult]


class FakeCommandExecutor:
    """Recording CommandExecutor adapter with configurable responses."""

    def __init__(self, responder: CommandResponder | None = None) -> None:
        self.calls: list[RecordedCommand] = []
        self._responder = responder

    def run(
        self,
        args: Sequence[str],
        *,
        input_text: str | None = None,
        cwd: str | None = None,
        stream_output: bool = False,
    ) -> CommandResult:
        cmd = tuple(args)
        self.calls.append(
            RecordedCommand(
                args=cmd,
                input_text=input_text,
                cwd=cwd,
                stream_output=stream_output,
            )
        )
        if self._responder is not None:
            return self._responder(cmd, input_text)
        return CommandResult(args=cmd, returncode=0)


def test_submit_defaults_to_t4_gpu() -> None:
    executor = FakeCommandExecutor()
    launcher = ColabJobLauncher(executor)
    spec = ColabJobSpec(dataset="pathmnist")

    result = launcher.submit(spec)

    assert result.gpu == "T4"
    assert executor.calls[0].args == (
        "colab",
        "new",
        "-s",
        "lc-sweep-pathmnist-s0-1-2",
        "--gpu",
        "T4",
    )


@pytest.mark.parametrize("gpu", ["L4", "A100"])
def test_submit_allows_explicit_l4_and_a100_overrides(gpu: ColabGpu) -> None:
    executor = FakeCommandExecutor()
    launcher = ColabJobLauncher(executor)
    spec = ColabJobSpec(dataset="pathmnist", gpu=gpu)

    result = launcher.submit(spec)

    assert result.gpu == gpu
    assert executor.calls[0].args == (
        "colab",
        "new",
        "-s",
        "lc-sweep-pathmnist-s0-1-2",
        "--gpu",
        gpu,
    )


@pytest.mark.parametrize("bad_gpu", ["H100", "V100", "G4", "t4", "CPU", ""])
def test_submit_rejects_unsupported_gpu_before_executor(bad_gpu: str) -> None:
    executor = FakeCommandExecutor()
    launcher = ColabJobLauncher(executor)

    with pytest.raises(ValueError, match="unsupported"):
        spec = ColabJobSpec(dataset="pathmnist", gpu=bad_gpu)  # type: ignore[arg-type]
        launcher.submit(spec)

    assert executor.calls == []


def test_submit_propagates_two_account_seed_shards_drive_paths_and_resume() -> None:
    executor_a = FakeCommandExecutor()
    launcher_a = ColabJobLauncher(executor_a)
    spec_a = ColabJobSpec(dataset="pathmnist", mode="sweep", seeds=(2, 0, 1))

    result_a = launcher_a.submit(spec_a)

    expected_cmd_a = (
        "python",
        "-m",
        "looped_convnext.shard_cli",
        "--dataset",
        "pathmnist",
        "--mode",
        "sweep",
        "--seeds",
        "0,1,2",
        "--output-dir",
        "/content/drive/MyDrive/Looped-convNet/outputs",
        "--resume",
        "--precision",
        "auto",
        "--device",
        "cuda",
    )
    assert result_a.session_name == "lc-sweep-pathmnist-s0-1-2"
    assert result_a.seeds == (0, 1, 2)
    assert result_a.remote_command == expected_cmd_a
    assert [call.args for call in executor_a.calls] == [
        ("colab", "new", "-s", "lc-sweep-pathmnist-s0-1-2", "--gpu", "T4"),
        ("colab", "drivemount", "-s", "lc-sweep-pathmnist-s0-1-2", "/content/drive"),
        ("colab", "exec", "-s", "lc-sweep-pathmnist-s0-1-2", "--timeout", "0"),
    ]
    assert executor_a.calls[0].stream_output is False
    assert executor_a.calls[1].stream_output is True
    assert executor_a.calls[1].input_text is None
    assert executor_a.calls[2].stream_output is True
    bootstrap_a = executor_a.calls[2].input_text
    assert bootstrap_a is not None
    parsed_a = ast.parse(bootstrap_a)
    runner_cmd_literals = [
        ast.literal_eval(node.value)
        for node in parsed_a.body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "RUNNER_COMMAND" for t in node.targets)
    ]
    assert runner_cmd_literals == [list(expected_cmd_a)]
    assert "git" in bootstrap_a
    assert "pip" in bootstrap_a
    assert "--no-deps" not in bootstrap_a
    assert "DRIVE_OUTPUT_DIR.mkdir" in bootstrap_a

    executor_b = FakeCommandExecutor()
    launcher_b = ColabJobLauncher(executor_b)
    spec_b = ColabJobSpec(dataset="pathmnist", mode="sweep", seeds=(3, 4), resume=False)

    result_b = launcher_b.submit(spec_b)

    assert result_b.session_name == "lc-sweep-pathmnist-s3-4"
    assert result_b.session_name != result_a.session_name
    assert result_b.seeds == (3, 4)
    assert result_b.resume is False
    assert result_b.remote_command == (
        "python",
        "-m",
        "looped_convnext.shard_cli",
        "--dataset",
        "pathmnist",
        "--mode",
        "sweep",
        "--seeds",
        "3,4",
        "--output-dir",
        "/content/drive/MyDrive/Looped-convNet/outputs",
        "--no-resume",
        "--precision",
        "auto",
        "--device",
        "cuda",
    )


def test_submit_rejects_output_dir_outside_drive_mount_before_executor() -> None:
    executor = FakeCommandExecutor()
    launcher = ColabJobLauncher(executor)

    with pytest.raises(ValueError, match="drive_output_dir"):
        launcher.submit(
            ColabJobSpec(
                dataset="pathmnist",
                drive_mount_path="/content/drive",
                drive_output_dir="/content/local_out",
            )
        )

    assert executor.calls == []


def test_submit_halts_and_raises_on_failed_colab_command() -> None:
    def responder(args: tuple[str, ...], input_text: str | None) -> CommandResult:
        if args[1] == "drivemount":
            return CommandResult(args=args, returncode=1, stderr="drive auth denied")
        return CommandResult(args=args, returncode=0)

    executor = FakeCommandExecutor(responder=responder)
    launcher = ColabJobLauncher(executor)

    with pytest.raises(ColabCommandError, match="drive auth denied") as exc_info:
        launcher.submit(ColabJobSpec(dataset="pathmnist"))

    assert exc_info.value.returncode == 1
    assert [call.args[1] for call in executor.calls] == ["new", "drivemount"]


def test_status_parses_active_sessions_and_empty_state() -> None:
    sample_output = (
        "[lc-sweep-pathmnist-s0-1-2] m-s-abc123 | Hardware: T4 | Shape: Standard | "
        "Variant: GPU | Status: IDLE\n"
        "  Last Execution: train.py | Cell: 1 at 2026-12-31T12:00:00Z\n"
        "[lc-pilot-pathmnist-s0] m-s-def456 | Hardware: L4 | Shape: High-RAM | "
        "Variant: GPU | Status: BUSY (exec)\n"
    )
    executor = FakeCommandExecutor(
        responder=lambda args, _: CommandResult(args=args, returncode=0, stdout=sample_output)
    )
    launcher = ColabJobLauncher(executor)

    result = launcher.status()

    assert executor.calls[0].args == ("colab", "status")
    assert len(result.sessions) == 2
    assert result.sessions[0].name == "lc-sweep-pathmnist-s0-1-2"
    assert result.sessions[0].endpoint == "m-s-abc123"
    assert result.sessions[0].hardware == "T4"
    assert result.sessions[0].shape == "Standard"
    assert result.sessions[0].variant == "GPU"
    assert result.sessions[0].status == "IDLE"
    assert result.sessions[0].last_execution == "train.py | Cell: 1 at 2026-12-31T12:00:00Z"
    assert result.sessions[1].name == "lc-pilot-pathmnist-s0"
    assert result.sessions[1].hardware == "L4"
    assert result.sessions[1].status == "BUSY (exec)"

    named_executor = FakeCommandExecutor(
        responder=lambda args, _: CommandResult(
            args=args,
            returncode=0,
            stdout="[colab] No active sessions.\n",
        )
    )
    named_result = ColabJobLauncher(named_executor).status("lc-sweep-pathmnist-s0-1-2")
    assert named_executor.calls[0].args == ("colab", "status", "-s", "lc-sweep-pathmnist-s0-1-2")
    assert named_result.sessions == ()


def test_stop_dispatches_single_all_default_and_rejects_conflict() -> None:
    executor = FakeCommandExecutor()
    launcher = ColabJobLauncher(executor)

    single = launcher.stop(session_name="lc-sweep-pathmnist-s0-1-2")
    all_res = launcher.stop(stop_all=True)
    default_res = launcher.stop()

    assert single.session_name == "lc-sweep-pathmnist-s0-1-2"
    assert single.stopped_all is False
    assert all_res.stopped_all is True
    assert default_res.session_name is None
    assert [call.args for call in executor.calls] == [
        ("colab", "stop", "-s", "lc-sweep-pathmnist-s0-1-2"),
        ("colab", "stop", "--all"),
        ("colab", "stop"),
    ]

    conflict_executor = FakeCommandExecutor()
    with pytest.raises(ValueError, match="stop_all"):
        ColabJobLauncher(conflict_executor).stop(session_name="s1", stop_all=True)
    assert conflict_executor.calls == []


def test_fetch_recursively_downloads_json_and_skips_checkpoints(tmp_path: Path) -> None:
    remote_root = "/content/drive/MyDrive/Looped-convNet/outputs"

    def responder(args: tuple[str, ...], _: str | None) -> CommandResult:
        if args[1] == "ls" and args[4] == remote_root:
            return CommandResult(
                args=args,
                returncode=0,
                stdout=(
                    "checkpoints/\n"
                    "metrics/\n"
                    "pilot/\n"
                    "probes/\n"
                    "pilot_report.json\n"
                    "stray_model.pt\n"
                    "notes..txt\n"
                ),
            )
        if args[1] == "ls" and args[4] == f"{remote_root}/metrics":
            return CommandResult(
                args=args,
                returncode=0,
                stdout=(
                    "pathmnist__Looped__n450__s0.json\n"
                    "pathmnist__Distinct__n450__s0.json\n"
                    "accidental.pt\n"
                    ".partial.tmp\n"
                ),
            )
        if args[1] == "ls" and args[4] == f"{remote_root}/pilot":
            return CommandResult(
                args=args,
                returncode=0,
                stdout="checkpoints/\nmetrics/\n",
            )
        if args[1] == "ls" and args[4] == f"{remote_root}/pilot/metrics":
            return CommandResult(
                args=args,
                returncode=0,
                stdout="run_a.json\n",
            )
        if args[1] == "ls" and args[4] == f"{remote_root}/probes":
            return CommandResult(
                args=args,
                returncode=0,
                stdout="probe_a.json\n",
            )
        return CommandResult(args=args, returncode=0)

    executor = FakeCommandExecutor(responder=responder)
    launcher = ColabJobLauncher(executor)
    local_dir = tmp_path / "synced"

    result = launcher.fetch(
        session_name="lc-sweep-pathmnist-s0-1-2",
        drive_output_dir=remote_root,
        local_dir=local_dir,
    )

    ls_paths = [call.args[4] for call in executor.calls if call.args[1] == "ls"]
    assert ls_paths == [
        remote_root,
        f"{remote_root}/metrics",
        f"{remote_root}/pilot",
        f"{remote_root}/pilot/metrics",
        f"{remote_root}/probes",
    ]

    downloads = [
        (call.args[4], call.args[5])
        for call in executor.calls
        if call.args[1] == "download"
    ]
    expected_downloads = [
        (
            f"{remote_root}/metrics/pathmnist__Distinct__n450__s0.json",
            str(local_dir / "metrics" / "pathmnist__Distinct__n450__s0.json"),
        ),
        (
            f"{remote_root}/metrics/pathmnist__Looped__n450__s0.json",
            str(local_dir / "metrics" / "pathmnist__Looped__n450__s0.json"),
        ),
        (
            f"{remote_root}/pilot/metrics/run_a.json",
            str(local_dir / "pilot" / "metrics" / "run_a.json"),
        ),
        (f"{remote_root}/pilot_report.json", str(local_dir / "pilot_report.json")),
        (
            f"{remote_root}/probes/probe_a.json",
            str(local_dir / "probes" / "probe_a.json"),
        ),
    ]
    assert downloads == expected_downloads
    assert result.downloaded_files == tuple(local for _, local in expected_downloads)
    assert result.skipped_entries == (
        "checkpoints/",
        "metrics/.partial.tmp",
        "metrics/accidental.pt",
        "notes..txt",
        "pilot/checkpoints/",
        "stray_model.pt",
    )
    assert (local_dir / "metrics").is_dir()
    assert (local_dir / "pilot" / "metrics").is_dir()
    assert (local_dir / "probes").is_dir()


def test_fetch_handles_flat_dir_empty_dir_root_rejection_and_traversal(tmp_path: Path) -> None:
    remote_root = "/content/drive/MyDrive/Looped-convNet/outputs"

    flat_executor = FakeCommandExecutor(
        responder=lambda args, _: (
            CommandResult(args=args, returncode=0, stdout="summary.json\nweights.pt\n")
            if args[1] == "ls"
            else CommandResult(args=args, returncode=0)
        )
    )
    flat_result = ColabJobLauncher(flat_executor).fetch(
        session_name="lc-pilot-pathmnist-s0",
        drive_output_dir=remote_root,
        local_dir=tmp_path / "flat",
    )
    assert [call.args[1] for call in flat_executor.calls] == ["ls", "download"]
    assert flat_result.downloaded_files == (str(tmp_path / "flat" / "summary.json"),)
    assert flat_result.skipped_entries == ("weights.pt",)

    empty_executor = FakeCommandExecutor(
        responder=lambda args, _: CommandResult(args=args, returncode=0, stdout="")
    )
    empty_result = ColabJobLauncher(empty_executor).fetch(
        session_name="lc-pilot-pathmnist-s0",
        drive_output_dir=remote_root,
        local_dir=tmp_path / "empty",
    )
    assert empty_result.downloaded_files == ()
    assert empty_result.skipped_entries == ()

    with pytest.raises(ValueError, match="root"):
        ColabJobSpec(dataset="pathmnist", drive_mount_path="/", drive_output_dir="/outputs")

    root_executor = FakeCommandExecutor()
    with pytest.raises(ValueError, match="root"):
        ColabJobLauncher(root_executor).fetch(
            session_name="lc-pilot-pathmnist-s0",
            drive_output_dir="/",
            local_dir=tmp_path / "root",
        )
    assert root_executor.calls == []

    traversal_executor = FakeCommandExecutor(
        responder=lambda args, _: CommandResult(args=args, returncode=0, stdout="../escape.json\n")
    )
    with pytest.raises(ValueError, match="unsafe remote entry"):
        ColabJobLauncher(traversal_executor).fetch(
            session_name="lc-pilot-pathmnist-s0",
            drive_output_dir=remote_root,
            local_dir=tmp_path / "traversal",
        )
    assert [call.args[1] for call in traversal_executor.calls] == ["ls"]


def test_colab_cli_submit_status_fetch_stop_and_gpu_validation(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    executor = FakeCommandExecutor()
    assert colab_cli_main(["submit"], executor=executor) == 0
    submit_payload = json.loads(capsys.readouterr().out)
    assert submit_payload["gpu"] == "T4"
    assert submit_payload["seeds"] == [0, 1, 2]
    assert submit_payload["resume"] is True
    assert executor.calls[0].args == (
        "colab",
        "new",
        "-s",
        "lc-sweep-pathmnist-s0-1-2",
        "--gpu",
        "T4",
    )

    override_executor = FakeCommandExecutor()
    assert (
        colab_cli_main(
            ["submit", "--gpu", "A100", "--seeds", "3,4", "--no-resume", "--mode", "pilot"],
            executor=override_executor,
        )
        == 0
    )
    override_payload = json.loads(capsys.readouterr().out)
    assert override_payload["gpu"] == "A100"
    assert override_payload["seeds"] == [3, 4]
    assert override_payload["resume"] is False
    assert "--no-resume" in override_payload["remote_command"]

    bad_gpu_executor = FakeCommandExecutor()
    with pytest.raises(SystemExit) as exc_info:
        colab_cli_main(["submit", "--gpu", "H100"], executor=bad_gpu_executor)
    assert exc_info.value.code == 2
    assert bad_gpu_executor.calls == []

    status_executor = FakeCommandExecutor(
        responder=lambda args, _: CommandResult(
            args=args,
            returncode=0,
            stdout="[s0] ep-1 | Hardware: T4 | Shape: Standard | Variant: GPU | Status: IDLE\n",
        )
    )
    assert colab_cli_main(["status", "--session", "s0"], executor=status_executor) == 0
    status_payload = json.loads(capsys.readouterr().out)
    assert status_payload["sessions"][0]["name"] == "s0"
    assert status_executor.calls[0].args == ("colab", "status", "-s", "s0")

    remote_root = "/content/drive/MyDrive/Looped-convNet/outputs"
    fetch_executor = FakeCommandExecutor(
        responder=lambda args, _: (
            CommandResult(args=args, returncode=0, stdout="report.json\nmodel.pt\n")
            if args[1] == "ls"
            else CommandResult(args=args, returncode=0)
        )
    )
    local_dir = tmp_path / "cli_fetch"
    assert (
        colab_cli_main(
            [
                "fetch",
                "--session",
                "s0",
                "--drive-output-dir",
                remote_root,
                "--local-dir",
                str(local_dir),
            ],
            executor=fetch_executor,
        )
        == 0
    )
    fetch_payload = json.loads(capsys.readouterr().out)
    assert fetch_payload["downloaded_files"] == [str(local_dir / "report.json")]
    assert fetch_payload["skipped_entries"] == ["model.pt"]

    stop_executor = FakeCommandExecutor()
    assert colab_cli_main(["stop", "--all"], executor=stop_executor) == 0
    stop_payload = json.loads(capsys.readouterr().out)
    assert stop_payload["stopped_all"] is True
    assert stop_executor.calls[0].args == ("colab", "stop", "--all")


def test_subprocess_command_executor_captures_and_streams_output(tmp_path: Path) -> None:
    executor = SubprocessCommandExecutor()
    script = (
        "import sys; "
        "data = sys.stdin.read(); "
        "sys.stdout.write('out:' + data); "
        "sys.stderr.write('err:ok'); "
        "raise SystemExit(3)"
    )

    captured = executor.run([sys.executable, "-c", script], input_text="ping")
    assert captured.returncode == 3
    assert captured.stdout == "out:ping"
    assert captured.stderr == "err:ok"
    assert captured.args == (sys.executable, "-c", script)

    streamed_script = "import os, sys; sys.stdout.write(os.getcwd()); raise SystemExit(4)"
    streamed = executor.run(
        [sys.executable, "-c", streamed_script],
        cwd=str(tmp_path),
        stream_output=True,
    )
    assert streamed.returncode == 4
    assert streamed.stdout == ""
    assert streamed.stderr == ""


def test_fallback_notebook_matches_cli_runner_entrypoint() -> None:
    notebook_path = Path(__file__).resolve().parents[1] / "colab" / "runner.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))

    assert notebook["nbformat"] == 4
    assert notebook["metadata"]["accelerator"] == "GPU"
    assert notebook["metadata"]["colab"]["gpuType"] == "T4"

    code_cells = [
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    ]
    assert len(code_cells) == 4
    for source in code_cells:
        ast.parse(source)

    joined_code = "\n".join(code_cells)
    assert "drive.mount" in joined_code
    assert "--no-deps" not in joined_code
    for token in ("clone", "fetch", "checkout", "symbolic-ref", "pull", "pip", "install", "-e"):
        assert token in code_cells[2]

    params_cell = code_cells[0]
    runner_cell = code_cells[3]

    for overrides, expected_cmd, expected_spec in [
        (
            {},
            (
                "python",
                "-m",
                "looped_convnext.shard_cli",
                "--dataset",
                "pathmnist",
                "--mode",
                "sweep",
                "--seeds",
                "0,1,2",
                "--output-dir",
                "/content/drive/MyDrive/Looped-convNet/outputs",
                "--resume",
                "--precision",
                "auto",
                "--device",
                "cuda",
            ),
            ColabJobSpec(dataset="pathmnist", mode="sweep", seeds=(0, 1, 2), resume=True),
        ),
        (
            {"SEEDS": "3,4", "MODE": "pilot", "RESUME": False},
            (
                "python",
                "-m",
                "looped_convnext.shard_cli",
                "--dataset",
                "pathmnist",
                "--mode",
                "pilot",
                "--seeds",
                "3,4",
                "--output-dir",
                "/content/drive/MyDrive/Looped-convNet/outputs",
                "--no-resume",
                "--precision",
                "auto",
                "--device",
                "cuda",
            ),
            ColabJobSpec(dataset="pathmnist", mode="pilot", seeds=(3, 4), resume=False),
        ),
    ]:
        notebook_executor = FakeCommandExecutor()
        namespace: dict[str, object] = {"COMMAND_EXECUTOR": notebook_executor}
        exec(params_cell, namespace)
        namespace.update(overrides)
        exec(runner_cell, namespace)

        assert len(notebook_executor.calls) == 1
        call = notebook_executor.calls[0]
        assert call.cwd == "/content/Looped-convNet"
        assert call.stream_output is True
        assert call.args == expected_cmd

        cli_executor = FakeCommandExecutor()
        submit_result = ColabJobLauncher(cli_executor).submit(expected_spec)
        assert call.args == submit_result.remote_command


@pytest.mark.parametrize(
    ("preset", "expected_session", "expected_seeds", "expected_command"),
    [
        (
            "smoke-test",
            "lc-smoke-test-pathmnist-s0",
            [0],
            "python -m looped_convnext.shard_cli --dataset pathmnist --mode pilot --seeds 0 "
            "--output-dir /content/drive/MyDrive/Looped-convNet/outputs --resume "
            "--precision auto --device cuda --download --arms Distinct --sample-sizes 450 "
            "--pilot-lrs 0.001 --pilot-residual-scales 1.0 --steps 20 "
            "--checkpoint-retention none --report-name smoke_test__pathmnist__s0",
        ),
        (
            "pilot",
            "lc-pilot-pathmnist-s0",
            [0],
            "python -m looped_convnext.shard_cli --dataset pathmnist --mode pilot --seeds 0 "
            "--output-dir /content/drive/MyDrive/Looped-convNet/outputs --resume "
            "--precision auto --device cuda --download",
        ),
        (
            "pathmnist-sweep-a",
            "lc-sweep-pathmnist-s0-1-2",
            [0, 1, 2],
            "python -m looped_convnext.shard_cli --dataset pathmnist --mode sweep --seeds 0,1,2 "
            "--output-dir /content/drive/MyDrive/Looped-convNet/outputs --resume "
            "--precision auto --device cuda --download",
        ),
        (
            "pathmnist-sweep-b",
            "lc-sweep-pathmnist-s3-4",
            [3, 4],
            "python -m looped_convnext.shard_cli --dataset pathmnist --mode sweep --seeds 3,4 "
            "--output-dir /content/drive/MyDrive/Looped-convNet/outputs --resume "
            "--precision auto --device cuda --download",
        ),
        (
            "cifar10-confirm",
            "lc-sweep-cifar10-s0-1-2-3-4",
            [0, 1, 2, 3, 4],
            "python -m looped_convnext.shard_cli --dataset cifar10 --mode sweep "
            "--seeds 0,1,2,3,4 "
            "--output-dir /content/drive/MyDrive/Looped-convNet/outputs --resume "
            "--precision auto --device cuda --download",
        ),
        (
            "probes",
            "lc-probes-pathmnist-s0-1-2-3-4",
            [0, 1, 2, 3, 4],
            "python -m looped_convnext.probe_cli --all-checkpoints --dataset pathmnist "
            "--seeds 0,1,2,3,4 "
            "--output-dir /content/drive/MyDrive/Looped-convNet/outputs --resume "
            "--device cuda --download",
        ),
    ],
)
def test_named_presets_default_t4_and_match_cli_and_notebook(
    capsys: pytest.CaptureFixture[str],
    preset: ColabPresetName,
    expected_session: str,
    expected_seeds: list[int],
    expected_command: str,
) -> None:
    assert preset in VALID_COLAB_PRESETS

    cli_executor = FakeCommandExecutor()
    code = colab_cli_main(["submit", "--preset", preset], executor=cli_executor)
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["gpu"] == "T4"
    assert payload["session_name"] == expected_session
    assert payload["seeds"] == expected_seeds
    assert cli_executor.calls[0].args == ("colab", "new", "-s", expected_session, "--gpu", "T4")

    remote_command = tuple(payload["remote_command"])
    assert remote_command == tuple(expected_command.split(" "))

    notebook_path = Path(__file__).resolve().parents[1] / "colab" / "runner.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    code_cells = [
        "".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"
    ]
    nb_executor = FakeCommandExecutor()
    namespace: dict[str, object] = {"COMMAND_EXECUTOR": nb_executor}
    exec(code_cells[0], namespace)
    namespace["PRESET"] = preset
    exec(code_cells[3], namespace)
    assert len(nb_executor.calls) == 1
    assert nb_executor.calls[0].args == remote_command


def test_preset_overrides_extra_args_and_invalid_preset_rejection(
    capsys: pytest.CaptureFixture[str],
) -> None:
    override_executor = FakeCommandExecutor()
    code = colab_cli_main(
        [
            "submit",
            "--preset",
            "pathmnist-sweep-a",
            "--gpu",
            "L4",
            "--seeds",
            "1,2",
            "--extra-arg=--residual-scale",
            "--extra-arg=1/R",
        ],
        executor=override_executor,
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["gpu"] == "L4"
    assert payload["seeds"] == [1, 2]
    assert payload["remote_command"][-2:] == ["--residual-scale", "1/R"]

    smoke_override = build_preset_job_spec("smoke-test", dataset="cifar10", seeds=(2,))
    assert smoke_override.resolved_session_name == "lc-pilot-cifar10-s2"
    assert smoke_override.gpu == "T4"

    with pytest.raises(ValueError, match="unsupported preset"):
        build_preset_job_spec("unknown-preset")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="mode='pilot'"):
        build_preset_job_spec("probes", mode="pilot")

    bad_executor = FakeCommandExecutor()
    with pytest.raises(SystemExit) as exc_info:
        colab_cli_main(["submit", "--preset", "bad-preset"], executor=bad_executor)
    assert exc_info.value.code == 2
    assert bad_executor.calls == []


def test_bootstrap_aborts_before_any_work_when_drive_is_not_mounted(tmp_path: Path) -> None:
    # `colab drivemount` exits 0 even when the mount fails, so the remote script must check.
    drive = tmp_path / "drive"
    output_dir = drive / "MyDrive" / "outputs"
    repo_dir = tmp_path / "repo"
    executor = FakeCommandExecutor()
    ColabJobLauncher(executor).submit(
        ColabJobSpec(
            dataset="pathmnist",
            drive_mount_path=str(drive),
            drive_output_dir=str(output_dir),
            remote_repo_dir=str(repo_dir),
            repo_url=str(tmp_path / "missing-origin"),
        )
    )
    bootstrap = executor.calls[2].input_text
    assert bootstrap is not None

    result = SubprocessCommandExecutor().run([sys.executable, "-c", bootstrap])

    assert result.returncode == 1
    assert "Google Drive is not mounted" in result.stderr
    assert not output_dir.exists()
    assert not repo_dir.exists()


def test_bootstrap_relays_runner_output_when_kernel_stdout_is_not_a_file_descriptor(
    tmp_path: Path,
) -> None:
    # In a Colab kernel, output that a child process inherits never reaches `colab exec`.
    drive = tmp_path / "drive"
    repo_dir = tmp_path / "repo"
    (repo_dir / ".git").mkdir(parents=True)
    executor = FakeCommandExecutor()
    ColabJobLauncher(executor).submit(
        ColabJobSpec(
            dataset="pathmnist",
            drive_mount_path=str(drive),
            drive_output_dir=str(drive / "outputs"),
            remote_repo_dir=str(repo_dir),
        )
    )
    bootstrap = executor.calls[2].input_text
    assert bootstrap is not None

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stubs = {
        "git": "#!/bin/sh\nexit 0\n",
        "python": "#!/bin/sh\necho run finished\necho no conv engine >&2\nexit 7\n",
    }
    for name, body in stubs.items():
        (bin_dir / name).write_text(body, encoding="utf-8")
        (bin_dir / name).chmod(0o755)
    module_dir = tmp_path / "modules"
    module_dir.mkdir()
    (module_dir / "pip.py").write_text("", encoding="utf-8")
    kernel = "\n".join(
        [
            "import io, os, pathlib, sys",
            f"os.environ['PATH'] = {str(bin_dir)!r} + os.pathsep + os.environ['PATH']",
            f"os.environ['PYTHONPATH'] = {str(module_dir)!r}",
            "pathlib.Path.is_mount = lambda self: True",
            "real_stdout, sys.stdout = sys.stdout, io.StringIO()",
            "try:",
            f"    exec({bootstrap!r}, {{}})",
            "    failure = 'none'",
            "except Exception as exc:",
            "    failure = f'{type(exc).__name__} {exc.returncode}'",
            "real_stdout.write('KERNEL ' + sys.stdout.getvalue() + 'FAILURE ' + failure)",
        ]
    )

    result = SubprocessCommandExecutor().run([sys.executable, "-c", kernel])

    assert result.returncode == 0, result.stderr
    assert result.stdout == "KERNEL run finished\nno conv engine\nFAILURE CalledProcessError 7"


def test_relaying_executor_prints_child_output_through_python_stdout(
    capsys: pytest.CaptureFixture[str],
) -> None:
    executor = SubprocessCommandExecutor(relay_output=True)

    result = executor.run(
        ["sh", "-c", "echo step one; echo no conv engine >&2; exit 5"],
        stream_output=True,
    )

    assert result.returncode == 5
    assert result.stdout == "step one\nno conv engine\n"
    assert capsys.readouterr().out == "step one\nno conv engine\n"
    with pytest.raises(ValueError, match="input_text"):
        executor.run(["cat"], input_text="unused", stream_output=True)
