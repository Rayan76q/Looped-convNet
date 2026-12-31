"""Stubbed end-to-end launch-to-merge integration tests and README checks."""

from __future__ import annotations

import ast
import json
import re
import shlex
import shutil
from collections.abc import Sequence
from pathlib import Path

import pytest

from looped_convnext.adapters.synthetic_dataset import SyntheticDatasetAdapter
from looped_convnext.analysis_cli import main as analysis_main
from looped_convnext.colab_cli import main as colab_cli_main
from looped_convnext.probe_cli import main as probe_cli_main
from looped_convnext.shard_cli import main as shard_cli_main
from looped_convnext.types import CommandResult

SIMULATED_DRIVE_OUTPUT = "/content/drive/MyDrive/Looped-convNet/outputs"


def _parse_runner_command(bootstrap_script: str) -> list[str]:
    tree = ast.parse(bootstrap_script)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "RUNNER_COMMAND":
                    value = ast.literal_eval(node.value)
                    assert isinstance(value, list)
                    return [str(item) for item in value]
    raise AssertionError("RUNNER_COMMAND not found in bootstrap script")


def _remap_remote_args(args: Sequence[str], simulated_root: Path) -> tuple[str, list[str]]:
    assert args[:2] == ["python", "-m"]
    module = args[2]
    rest = list(args[3:])
    remapped: list[str] = []
    idx = 0
    while idx < len(rest):
        token = rest[idx]
        if token == "--output-dir":
            remapped.extend([token, str(simulated_root)])
            idx += 2
            continue
        if token == "--device":
            remapped.extend([token, "cpu"])
            idx += 2
            continue
        if token == "--download":
            remapped.append("--no-download")
            idx += 1
            continue
        remapped.append(token)
        idx += 1
    return module, remapped


class SimulatedColabExecutor:
    """Stub CommandExecutor executing Shard and Probe jobs on local simulated Drive."""

    def __init__(
        self,
        simulated_root: Path,
        adapter: SyntheticDatasetAdapter,
    ) -> None:
        self.simulated_root = simulated_root
        self.adapter = adapter
        self.gpu_provisions: list[tuple[str, str]] = []
        self.executed_modules: list[str] = []

    def _resolve_remote_path(self, remote_path: str) -> Path:
        assert remote_path.startswith(SIMULATED_DRIVE_OUTPUT)
        rel = remote_path.removeprefix(SIMULATED_DRIVE_OUTPUT).lstrip("/")
        return self.simulated_root / rel if rel else self.simulated_root

    def run(
        self,
        args: Sequence[str],
        *,
        input_text: str | None = None,
        cwd: str | None = None,
        stream_output: bool = False,
    ) -> CommandResult:
        cmd = tuple(args)
        subcmd = cmd[1]
        if subcmd == "new":
            session = cmd[cmd.index("-s") + 1]
            gpu = cmd[cmd.index("--gpu") + 1]
            self.gpu_provisions.append((session, gpu))
            return CommandResult(args=cmd, returncode=0)
        if subcmd == "drivemount":
            self.simulated_root.mkdir(parents=True, exist_ok=True)
            return CommandResult(args=cmd, returncode=0)
        if subcmd == "exec":
            assert input_text is not None
            remote_cmd = _parse_runner_command(input_text)
            module, cli_args = _remap_remote_args(remote_cmd, self.simulated_root)
            self.executed_modules.append(module)
            if module == "looped_convnext.shard_cli":
                rc = shard_cli_main(cli_args, dataset_adapter=self.adapter)
            elif module == "looped_convnext.probe_cli":
                rc = probe_cli_main(cli_args, dataset_adapter=self.adapter)
            else:
                raise AssertionError(f"unexpected remote module: {module!r}")
            return CommandResult(args=cmd, returncode=rc)
        if subcmd == "ls":
            remote_dir = self._resolve_remote_path(cmd[4])
            if not remote_dir.is_dir():
                return CommandResult(args=cmd, returncode=0, stdout="")
            lines = [
                f"{entry.name}/" if entry.is_dir() else entry.name
                for entry in sorted(remote_dir.iterdir(), key=lambda p: p.name)
            ]
            return CommandResult(args=cmd, returncode=0, stdout="\n".join(lines) + "\n")
        if subcmd == "download":
            src = self._resolve_remote_path(cmd[4])
            dst = Path(cmd[5])
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            return CommandResult(args=cmd, returncode=0)
        raise AssertionError(f"unexpected colab subcommand: {cmd!r}")


def test_stubbed_end_to_end_launch_probe_fetch_and_merge_pipeline(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    drive_a = tmp_path / "simulated_drive_a"
    drive_b = tmp_path / "simulated_drive_b"
    adapter = SyntheticDatasetAdapter(
        image_size=16,
        num_classes=4,
        train_pool_size=24,
        val_size=8,
        test_size=8,
    )
    exec_a = SimulatedColabExecutor(drive_a, adapter)
    exec_b = SimulatedColabExecutor(drive_b, adapter)
    shared_args = [
        "--extra-arg=--sample-sizes",
        "--extra-arg=8,16",
        "--extra-arg=--steps",
        "--extra-arg=1",
        "--extra-arg=--batch-size",
        "--extra-arg=4",
        "--extra-arg=--image-size",
        "--extra-arg=16",
        "--extra-arg=--num-classes",
        "--extra-arg=4",
        "--extra-arg=--probe-sample-sizes",
        "--extra-arg=8",
        "--extra-arg=--checkpoint-retention",
        "--extra-arg=probe_targets",
    ]

    assert (
        colab_cli_main(
            [
                "submit",
                "--preset",
                "pathmnist-sweep-a",
                "--dataset",
                "synthetic",
                "--seeds",
                "0,1",
                *shared_args,
            ],
            executor=exec_a,
        )
        == 0
    )
    capsys.readouterr()

    assert (
        colab_cli_main(
            [
                "submit",
                "--preset",
                "pathmnist-sweep-b",
                "--dataset",
                "synthetic",
                "--seeds",
                "2,3",
                *shared_args,
            ],
            executor=exec_b,
        )
        == 0
    )
    capsys.readouterr()

    assert exec_a.gpu_provisions == [("lc-sweep-synthetic-s0-1", "T4")]
    assert exec_b.gpu_provisions == [("lc-sweep-synthetic-s2-3", "T4")]
    assert list((drive_a / "checkpoints").glob("*.pt"))

    # Run batch Probes preset on Shard A seed 0, then verify --resume skips already computed Probes.
    probe_args = [
        "submit",
        "--preset",
        "probes",
        "--dataset",
        "synthetic",
        "--seeds",
        "0",
        "--extra-arg=--extra-passes",
        "--extra-arg=6,8",
        "--extra-arg=--euler-passes",
        "--extra-arg=6",
        "--extra-arg=--batch-size",
        "--extra-arg=4",
    ]
    assert colab_cli_main(probe_args, executor=exec_a) == 0
    capsys.readouterr()
    probe_files_first = sorted((drive_a / "probes").glob("*.json"))
    assert len(probe_files_first) == 5

    assert colab_cli_main(probe_args, executor=exec_a) == 0
    probe_submit_out = capsys.readouterr().out
    # Second invocation reports skipped probe IDs through simulated probe_cli stdout.
    assert "skipped_probe_ids" in probe_submit_out
    assert "executed_probe_ids" in probe_submit_out
    probe_resume_payload = json.loads(probe_submit_out.split("\n{", 1)[0])
    assert probe_resume_payload["executed_probe_ids"] == []
    assert len(probe_resume_payload["skipped_probe_ids"]) == 5

    # Fetch lightweight JSONs locally and confirm .pt checkpoints remain on simulated Drive.
    fetched_a = tmp_path / "fetched_a"
    fetched_b = tmp_path / "fetched_b"
    assert (
        colab_cli_main(
            ["fetch", "--session", "lc-sweep-synthetic-s0-1", "--local-dir", str(fetched_a)],
            executor=exec_a,
        )
        == 0
    )
    fetch_a_payload = json.loads(capsys.readouterr().out)
    assert "checkpoints/" in fetch_a_payload["skipped_entries"]
    assert list(fetched_a.rglob("*.pt")) == []
    assert list((fetched_a / "metrics").glob("*.json"))
    assert len(list((fetched_a / "probes").glob("*.json"))) == 5

    assert (
        colab_cli_main(
            ["fetch", "--session", "lc-sweep-synthetic-s2-3", "--local-dir", str(fetched_b)],
            executor=exec_b,
        )
        == 0
    )
    fetch_b_payload = json.loads(capsys.readouterr().out)
    assert "checkpoints/" in fetch_b_payload["skipped_entries"]
    assert list(fetched_b.rglob("*.pt")) == []

    # Merge both fetched Shards and produce H1/H2/H3 verdicts plus defense artifacts.
    analysis_out = tmp_path / "analysis_out"
    assert (
        analysis_main(
            [
                "--shard-dirs",
                str(fetched_a),
                str(fetched_b),
                "--output-dir",
                str(analysis_out),
                "--dataset",
                "synthetic",
                "--sample-sizes",
                "8,16",
                "--seeds",
                "0,1,2,3",
            ]
        )
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    assert report["merged"]["missing_run_ids"] == []
    assert report["merged"]["conflicts"] == []
    assert len(report["merged"]["runs"]) == 40
    for hypothesis_id in ("H1", "H2", "H3"):
        assert report["hypotheses"][hypothesis_id]["verdict"] in {
            "confirmed",
            "refuted",
            "inconclusive",
        }
    assert report["hypotheses"]["H1"]["comparisons"]["delta_scarce_minus_full"]["n_seeds"] == 4
    assert len(report["mcnemar_results"]) >= 1
    for png_name in (
        "sample_size_curves.png",
        "probe_early_exit_and_cosine.png",
        "probe_calibration_curves.png",
        "probe_paired_error_grid.png",
    ):
        assert Path(report["generated_files"][png_name]).read_bytes().startswith(
            b"\x89PNG\r\n\x1a\n"
        )
    assert Path(report["generated_files"]["analysis_report.md"]).is_file()
    assert Path(report["generated_files"]["analysis_summary.json"]).is_file()


def test_smoke_test_and_pilot_presets_execute_without_test_split_access(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    drive = tmp_path / "simulated_drive"
    adapter = SyntheticDatasetAdapter(
        image_size=16, num_classes=4, train_pool_size=24, val_size=8, test_size=8
    )
    executor = SimulatedColabExecutor(drive, adapter)
    tiny_args = [
        "--dataset",
        "synthetic",
        "--extra-arg=--sample-sizes",
        "--extra-arg=8",
        "--extra-arg=--batch-size",
        "--extra-arg=4",
        "--extra-arg=--image-size",
        "--extra-arg=16",
        "--extra-arg=--num-classes",
        "--extra-arg=4",
    ]

    assert colab_cli_main(["submit", "--preset", "smoke-test", *tiny_args], executor=executor) == 0
    assert (
        colab_cli_main(
            ["submit", "--preset", "pilot", *tiny_args, "--extra-arg=--steps", "--extra-arg=1"],
            executor=executor,
        )
        == 0
    )
    capsys.readouterr()

    smoke_report = json.loads((drive / "smoke_test__pathmnist__s0.json").read_text())
    assert smoke_report["total_runs"] == 1
    pilot_report = json.loads((drive / "pilot_report__synthetic__s0.json").read_text())
    assert set(pilot_report["recommended_lr_per_arm"]) == {
        "Distinct",
        "Looped",
        "Looped-SpatialUntied",
        "Narrow",
        "Short",
    }
    metrics = [json.loads(path.read_text()) for path in (drive / "metrics").glob("*.json")]
    assert metrics
    assert all(m["test_acc"] is None and m["ema_test_acc"] is None for m in metrics)
    assert list(drive.rglob("*.pt")) == []


class RecordingColabExecutor:
    """Stub CommandExecutor recording each command and reporting success."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, ...]] = []

    def run(
        self,
        args: Sequence[str],
        *,
        input_text: str | None = None,
        cwd: str | None = None,
        stream_output: bool = False,
    ) -> CommandResult:
        self.calls.append(tuple(args))
        return CommandResult(args=tuple(args), returncode=0)


def test_every_readme_colab_command_runs_and_sweeps_forward_frozen_pilot_settings(
    capsys: pytest.CaptureFixture[str],
) -> None:
    text = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    script = "\n".join(re.findall(r"```bash\n(.*?)```", text, flags=re.DOTALL))
    commands = [
        shlex.split(line, comments=True) for line in script.replace("\\\n", " ").splitlines()
    ]
    colab_commands = [argv[1:] for argv in commands if argv and argv[0] == "looped-colab"]
    assert colab_commands

    sweep_submits = 0
    for argv in colab_commands:
        executor = RecordingColabExecutor()
        assert colab_cli_main(argv, executor=executor) == 0, argv
        payload = json.loads(capsys.readouterr().out)
        assert executor.calls
        remote = payload.get("remote_command", [])
        if "--mode" in remote and remote[remote.index("--mode") + 1] == "sweep":
            sweep_submits += 1
            assert "--lr-per-arm" in remote, argv
            assert "--residual-scale" in remote, argv
    assert sweep_submits >= 3


def test_readme_covers_citations_presets_workflow_and_prose_standards() -> None:
    readme_path = Path(__file__).resolve().parents[1] / "README.md"
    text = readme_path.read_text(encoding="utf-8")

    required_tokens = (
        "arXiv:2612.37755",
        "LouisCroix/looped-convnext",
        "smoke-test",
        "pilot",
        "pathmnist-sweep-a",
        "pathmnist-sweep-b",
        "cifar10-confirm",
        "probes",
        "looped-colab",
        "colab/launch.py",
        "colab/runner.ipynb",
        "--gpu T4",
        "--gpu L4",
        "--gpu A100",
        "looped-analyze",
        "Google Drive",
        "AI-usage disclosure",
    )
    for token in required_tokens:
        assert token in text, f"README missing required token: {token!r}"

    for forbidden_char in ("\u2014", "\u2013", "\u2018", "\u2019", "\u201c", "\u201d"):
        assert forbidden_char not in text, f"README contains forbidden char {forbidden_char!r}"

    # Every Markdown heading outside fenced code blocks uses sentence case.
    prose_only = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    heading_re = re.compile(r"^#{1,6}\s+(.+)$", re.MULTILINE)
    allowed_caps = {
        "Looped-convNet",
        "ConvNeXt",
        "V2",
        "Arm",
        "Arms",
        "Sample",
        "Size",
        "Sizes",
        "Step",
        "Steps",
        "Run",
        "Runs",
        "Pilot",
        "Sweep",
        "Shard",
        "Shards",
        "Colab",
        "Job",
        "Jobs",
        "Probe",
        "Probes",
        "T4",
        "L4",
        "A100",
        "CLI",
        "GPU",
        "Drive",
        "Linux",
        "macOS",
        "Windows",
        "PathMNIST",
        "CIFAR-10",
        "H1",
        "H2",
        "H3",
        "AI-usage",
        "CPU",
        "JSON",
        "README",
    }
    for heading in heading_re.findall(prose_only):
        words = [w.strip("():,/.`") for w in heading.split()]
        for word in words[1:]:
            if not word or word in allowed_caps or not word[0].isalpha():
                continue
            assert not word[0].isupper(), f"Heading word not sentence case: {word!r} in {heading!r}"
