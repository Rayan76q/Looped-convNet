"""Seam tests for the hybrid Colab Job Launcher."""

from __future__ import annotations

import ast
import json
import sys
import types
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import pytest

from looped_convnext.adapters.subprocess_executor import SubprocessCommandExecutor
from looped_convnext.colab_cli import main as colab_cli_main
from looped_convnext.colab_launcher import (
    ColabCommandError,
    ColabGpu,
    ColabJobLauncher,
    ColabJobSpec,
)
from looped_convnext.types import CommandResult


@dataclass(frozen=True)
class RecordedCommand:
    """One command captured by FakeCommandExecutor."""

    args: tuple[str, ...]
    input_text: str | None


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
    ) -> CommandResult:
        cmd = tuple(args)
        self.calls.append(RecordedCommand(args=cmd, input_text=input_text))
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


def test_fetch_downloads_only_json_metrics_and_skips_checkpoints(tmp_path: Path) -> None:
    remote_root = "/content/drive/MyDrive/Looped-convNet/outputs"

    def responder(args: tuple[str, ...], _: str | None) -> CommandResult:
        if args[1] == "ls" and args[4] == remote_root:
            return CommandResult(
                args=args,
                returncode=0,
                stdout="checkpoints/\nmetrics/\npilot_report.json\nstray_model.pt\n",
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
    assert ls_paths == [remote_root, f"{remote_root}/metrics"]

    downloads = [
        (call.args[4], call.args[5])
        for call in executor.calls
        if call.args[1] == "download"
    ]
    expected_downloads = [
        (f"{remote_root}/pilot_report.json", str(local_dir / "pilot_report.json")),
        (
            f"{remote_root}/metrics/pathmnist__Distinct__n450__s0.json",
            str(local_dir / "metrics" / "pathmnist__Distinct__n450__s0.json"),
        ),
        (
            f"{remote_root}/metrics/pathmnist__Looped__n450__s0.json",
            str(local_dir / "metrics" / "pathmnist__Looped__n450__s0.json"),
        ),
    ]
    assert downloads == expected_downloads
    assert result.downloaded_files == tuple(local for _, local in expected_downloads)
    assert result.skipped_entries == (
        "checkpoints/",
        "stray_model.pt",
        "metrics/.partial.tmp",
        "metrics/accidental.pt",
    )
    assert (local_dir / "metrics").is_dir()


def test_fetch_handles_flat_remote_dir_empty_dir_and_rejects_traversal(tmp_path: Path) -> None:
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


def test_subprocess_command_executor_captures_stdout_stderr_and_stdin() -> None:
    executor = SubprocessCommandExecutor()
    script = (
        "import sys; "
        "data = sys.stdin.read(); "
        "sys.stdout.write('out:' + data); "
        "sys.stderr.write('err:ok'); "
        "raise SystemExit(3)"
    )

    result = executor.run([sys.executable, "-c", script], input_text="ping")

    assert result.returncode == 3
    assert result.stdout == "out:ping"
    assert result.stderr == "err:ok"
    assert result.args == (sys.executable, "-c", script)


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
    assert "git" in joined_code
    assert "pip" in joined_code
    assert "subprocess.run" in joined_code

    params_cell = code_cells[0]
    runner_cell = code_cells[3]

    for overrides, expected_cmd, expected_spec in [
        (
            {},
            [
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
            ],
            ColabJobSpec(dataset="pathmnist", mode="sweep", seeds=(0, 1, 2), resume=True),
        ),
        (
            {"SEEDS": "3,4", "MODE": "pilot", "RESUME": False},
            [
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
            ],
            ColabJobSpec(dataset="pathmnist", mode="pilot", seeds=(3, 4), resume=False),
        ),
    ]:
        recorded_runs: list[tuple[list[str], str | None, bool]] = []

        def _fake_run(
            cmd: Sequence[str],
            cwd: str | None = None,
            check: bool = False,
            _log: list[tuple[list[str], str | None, bool]] = recorded_runs,
        ) -> None:
            _log.append((list(cmd), cwd, check))

        fake_subprocess = types.SimpleNamespace(run=_fake_run)
        namespace: dict[str, object] = {}
        exec(params_cell, namespace)
        namespace.update(overrides)
        namespace["subprocess"] = fake_subprocess
        orig_subprocess = sys.modules.get("subprocess")
        sys.modules["subprocess"] = fake_subprocess  # type: ignore[assignment]
        try:
            exec(runner_cell, namespace)
        finally:
            if orig_subprocess is None:
                sys.modules.pop("subprocess", None)
            else:
                sys.modules["subprocess"] = orig_subprocess

        assert len(recorded_runs) == 1
        actual_cmd, actual_cwd, actual_check = recorded_runs[0]
        assert actual_cwd == "/content/Looped-convNet"
        assert actual_check is True
        assert actual_cmd == expected_cmd

        cli_executor = FakeCommandExecutor()
        submit_result = ColabJobLauncher(cli_executor).submit(expected_spec)
        assert actual_cmd == list(submit_result.remote_command)
