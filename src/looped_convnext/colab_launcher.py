"""Hybrid Colab Job launcher wrapping google-colab-cli via an injected CommandExecutor."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from looped_convnext.types import (
    VALID_PRECISION_MODES,
    VALID_RUN_MODES,
    CommandExecutor,
    CommandResult,
    PrecisionMode,
    RunMode,
    normalize_seeds,
)

ColabGpu = Literal["T4", "L4", "A100"]
ColabRunnerKind = Literal["shard", "probe"]
ColabPresetName = Literal[
    "smoke-test",
    "pilot",
    "pathmnist-sweep-a",
    "pathmnist-sweep-b",
    "cifar10-confirm",
    "probes",
]

VALID_COLAB_GPUS: tuple[ColabGpu, ...] = ("T4", "L4", "A100")
VALID_COLAB_RUNNER_KINDS: tuple[ColabRunnerKind, ...] = ("shard", "probe")
VALID_COLAB_PRESETS: tuple[ColabPresetName, ...] = (
    "smoke-test",
    "pilot",
    "pathmnist-sweep-a",
    "pathmnist-sweep-b",
    "cifar10-confirm",
    "probes",
)
DEFAULT_COLAB_GPU: ColabGpu = "T4"
DEFAULT_DRIVE_MOUNT_PATH = "/content/drive"
DEFAULT_DRIVE_OUTPUT_DIR = "/content/drive/MyDrive/Looped-convNet/outputs"
DEFAULT_REPO_URL = "https://github.com/Rayan76q/Looped-convNet.git"
DEFAULT_REMOTE_REPO_DIR = "/content/Looped-convNet"
RUNNER_ENTRYPOINT: tuple[str, ...] = ("python", "-m", "looped_convnext.shard_cli")
PROBE_ENTRYPOINT: tuple[str, ...] = ("python", "-m", "looped_convnext.probe_cli")

_SESSION_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
_SANITIZE_RE = re.compile(r"[^A-Za-z0-9_-]+")
_STATUS_LINE_RE = re.compile(
    r"^\[(?P<name>[^\]]+)\]\s+(?P<endpoint>\S+)\s+\|\s+"
    r"Hardware:\s*(?P<hardware>[^|]+?)\s+\|\s+"
    r"Shape:\s*(?P<shape>[^|]+?)\s+\|\s+"
    r"Variant:\s*(?P<variant>[^|]+?)"
    r"(?:\s+\|\s+Status:\s*(?P<status>.+))?$"
)


class ColabCommandError(RuntimeError):
    """Raised when a google-colab-cli invocation exits with a non-zero status."""

    def __init__(
        self,
        command: tuple[str, ...],
        returncode: int,
        stdout: str = "",
        stderr: str = "",
    ) -> None:
        self.command = command
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr
        detail = stderr.strip() or stdout.strip() or "no output"
        cmd_text = " ".join(command)
        super().__init__(f"command failed (exit {returncode}): {cmd_text} | {detail}")


def _validate_posix_abs_path(path: str, *, field_name: str) -> PurePosixPath:
    if not path or not path.startswith("/"):
        raise ValueError(f"{field_name} must be an absolute POSIX path, got {path!r}")
    if any(part == ".." for part in path.split("/")):
        raise ValueError(f"{field_name} must not contain '..' segments, got {path!r}")
    normalized = PurePosixPath(path)
    if normalized == PurePosixPath("/"):
        raise ValueError(f"{field_name} must not be root '/', got {path!r}")
    return normalized


def _validate_session_name(session_name: str) -> str:
    if not _SESSION_NAME_RE.match(session_name):
        raise ValueError(
            f"session_name must match {_SESSION_NAME_RE.pattern!r}, got {session_name!r}"
        )
    return session_name


def parse_seed_shard(raw: str) -> tuple[int, ...]:
    """Parse a comma-separated list of unique non-negative seed integers."""
    if not raw or not raw.strip():
        raise ValueError("seed shard must be non-empty")
    parts = [part.strip() for part in raw.split(",")]
    if any(not part for part in parts):
        raise ValueError(f"seed shard contains an empty entry: {raw!r}")
    parsed: list[int] = []
    for part in parts:
        try:
            seed = int(part)
        except ValueError as exc:
            raise ValueError(f"seed shard entries must be integers, got {part!r}") from exc
        parsed.append(seed)
    return normalize_seeds(parsed)


@dataclass(frozen=True)
class ColabJobSpec:
    """Validated specification for one Colab Job executing an assigned Shard."""

    dataset: str
    mode: RunMode = "sweep"
    seeds: tuple[int, ...] = (0, 1, 2)
    gpu: ColabGpu = DEFAULT_COLAB_GPU
    drive_mount_path: str = DEFAULT_DRIVE_MOUNT_PATH
    drive_output_dir: str = DEFAULT_DRIVE_OUTPUT_DIR
    resume: bool = True
    precision: PrecisionMode = "auto"
    session_name: str | None = None
    repo_url: str = DEFAULT_REPO_URL
    git_ref: str = "main"
    remote_repo_dir: str = DEFAULT_REMOTE_REPO_DIR
    extra_args: tuple[str, ...] = ()
    runner_kind: ColabRunnerKind = "shard"

    def __post_init__(self) -> None:
        if self.gpu not in VALID_COLAB_GPUS:
            supported = ", ".join(VALID_COLAB_GPUS)
            raise ValueError(f"unsupported gpu {self.gpu!r}; supported: {supported}")
        if self.runner_kind not in VALID_COLAB_RUNNER_KINDS:
            raise ValueError(f"unsupported runner_kind: {self.runner_kind!r}")
        if not self.dataset or self.dataset != self.dataset.strip():
            raise ValueError(
                f"dataset must be non-empty with no surrounding whitespace, got {self.dataset!r}"
            )
        if self.mode not in VALID_RUN_MODES:
            raise ValueError(f"unsupported mode: {self.mode!r}")
        if self.precision not in VALID_PRECISION_MODES:
            raise ValueError(f"unsupported precision mode: {self.precision!r}")
        object.__setattr__(self, "seeds", normalize_seeds(self.seeds))

        mount_path = _validate_posix_abs_path(
            self.drive_mount_path,
            field_name="drive_mount_path",
        )
        output_path = _validate_posix_abs_path(
            self.drive_output_dir,
            field_name="drive_output_dir",
        )
        repo_path = _validate_posix_abs_path(
            self.remote_repo_dir,
            field_name="remote_repo_dir",
        )
        if not output_path.is_relative_to(mount_path) or output_path == mount_path:
            raise ValueError(
                f"drive_output_dir ({self.drive_output_dir!r}) must be inside "
                f"drive_mount_path ({self.drive_mount_path!r})"
            )
        object.__setattr__(self, "drive_mount_path", str(mount_path))
        object.__setattr__(self, "drive_output_dir", str(output_path))
        object.__setattr__(self, "remote_repo_dir", str(repo_path))

        if self.session_name is not None:
            _validate_session_name(self.session_name)
        if not self.repo_url or not self.repo_url.strip():
            raise ValueError("repo_url must be non-empty")
        if not self.git_ref or not self.git_ref.strip():
            raise ValueError("git_ref must be non-empty")

    @property
    def resolved_session_name(self) -> str:
        """Return explicit session name or deterministic Shard-scoped name."""
        if self.session_name is not None:
            return self.session_name
        sanitized_dataset = _SANITIZE_RE.sub("-", self.dataset.lower()).strip("-") or "dataset"
        seed_label = "-".join(str(seed) for seed in self.seeds)
        kind_tag = "probes" if self.runner_kind == "probe" else self.mode
        return f"lc-{kind_tag}-{sanitized_dataset}-s{seed_label}"


@dataclass(frozen=True)
class _PresetDefaults:
    runner_kind: ColabRunnerKind
    dataset: str
    mode: RunMode
    seeds: tuple[int, ...]
    extra_args: tuple[str, ...]
    session_name: str | None = None


_PRESET_DEFAULTS: dict[ColabPresetName, _PresetDefaults] = {
    "smoke-test": _PresetDefaults(
        runner_kind="shard",
        dataset="pathmnist",
        mode="pilot",
        seeds=(0,),
        session_name="lc-smoke-test-pathmnist-s0",
        extra_args=(
            "--download",
            "--arms",
            "Distinct",
            "--sample-sizes",
            "450",
            "--pilot-lrs",
            "0.001",
            "--pilot-residual-scales",
            "1.0",
            "--steps",
            "20",
            "--checkpoint-retention",
            "none",
            "--report-name",
            "smoke_test__pathmnist__s0",
        ),
    ),
    "pilot": _PresetDefaults(
        runner_kind="shard",
        dataset="pathmnist",
        mode="pilot",
        seeds=(0,),
        extra_args=("--download",),
    ),
    "pathmnist-sweep-a": _PresetDefaults(
        runner_kind="shard",
        dataset="pathmnist",
        mode="sweep",
        seeds=(0, 1, 2),
        extra_args=("--download",),
    ),
    "pathmnist-sweep-b": _PresetDefaults(
        runner_kind="shard",
        dataset="pathmnist",
        mode="sweep",
        seeds=(3, 4),
        extra_args=("--download",),
    ),
    "cifar10-confirm": _PresetDefaults(
        runner_kind="shard",
        dataset="cifar10",
        mode="sweep",
        seeds=(0, 1, 2, 3, 4),
        extra_args=("--download",),
    ),
    "probes": _PresetDefaults(
        runner_kind="probe",
        dataset="pathmnist",
        mode="sweep",
        seeds=(0, 1, 2, 3, 4),
        extra_args=("--download",),
    ),
}


def build_preset_job_spec(
    preset: ColabPresetName,
    *,
    dataset: str | None = None,
    mode: RunMode | None = None,
    seeds: tuple[int, ...] | None = None,
    gpu: ColabGpu | None = None,
    drive_mount_path: str = DEFAULT_DRIVE_MOUNT_PATH,
    drive_output_dir: str = DEFAULT_DRIVE_OUTPUT_DIR,
    resume: bool | None = None,
    precision: PrecisionMode = "auto",
    session_name: str | None = None,
    repo_url: str = DEFAULT_REPO_URL,
    git_ref: str = "main",
    remote_repo_dir: str = DEFAULT_REMOTE_REPO_DIR,
    extra_args: tuple[str, ...] = (),
) -> ColabJobSpec:
    """Build a validated T4-default ColabJobSpec from a named workflow preset."""
    if preset not in _PRESET_DEFAULTS:
        supported = ", ".join(VALID_COLAB_PRESETS)
        raise ValueError(f"unsupported preset {preset!r}; supported: {supported}")
    defaults = _PRESET_DEFAULTS[preset]
    if defaults.runner_kind == "probe" and mode == "pilot":
        raise ValueError("preset 'probes' does not support mode='pilot'")

    resolved_dataset = dataset if dataset is not None else defaults.dataset
    resolved_mode = mode if mode is not None else defaults.mode
    resolved_seeds = normalize_seeds(seeds) if seeds is not None else defaults.seeds
    resolved_gpu = gpu if gpu is not None else DEFAULT_COLAB_GPU
    resolved_resume = resume if resume is not None else True

    if session_name is not None:
        resolved_session: str | None = session_name
    elif resolved_dataset == defaults.dataset and resolved_seeds == defaults.seeds:
        resolved_session = defaults.session_name
    else:
        resolved_session = None

    return ColabJobSpec(
        dataset=resolved_dataset,
        mode=resolved_mode,
        seeds=resolved_seeds,
        gpu=resolved_gpu,
        drive_mount_path=drive_mount_path,
        drive_output_dir=drive_output_dir,
        resume=resolved_resume,
        precision=precision,
        session_name=resolved_session,
        repo_url=repo_url,
        git_ref=git_ref,
        remote_repo_dir=remote_repo_dir,
        extra_args=(*defaults.extra_args, *extra_args),
        runner_kind=defaults.runner_kind,
    )


def build_remote_runner_command(spec: ColabJobSpec) -> tuple[str, ...]:
    """Build the shared Python runner command invoked by CLI and notebook."""
    if spec.runner_kind == "probe":
        return (
            *PROBE_ENTRYPOINT,
            "--all-checkpoints",
            "--dataset",
            spec.dataset,
            "--seeds",
            ",".join(str(seed) for seed in spec.seeds),
            "--output-dir",
            spec.drive_output_dir,
            "--resume" if spec.resume else "--no-resume",
            "--device",
            "cuda",
            *spec.extra_args,
        )
    return (
        *RUNNER_ENTRYPOINT,
        "--dataset",
        spec.dataset,
        "--mode",
        spec.mode,
        "--seeds",
        ",".join(str(seed) for seed in spec.seeds),
        "--output-dir",
        spec.drive_output_dir,
        "--resume" if spec.resume else "--no-resume",
        "--precision",
        spec.precision,
        "--device",
        "cuda",
        *spec.extra_args,
    )


def execute_job_command(
    spec: ColabJobSpec,
    executor: CommandExecutor,
    *,
    stream_output: bool = True,
) -> CommandResult:
    """Execute the shared remote runner command through an injected CommandExecutor."""
    command = build_remote_runner_command(spec)
    result = executor.run(command, cwd=spec.remote_repo_dir, stream_output=stream_output)
    if result.returncode != 0:
        raise ColabCommandError(
            command=command,
            returncode=result.returncode,
            stdout=result.stdout,
            stderr=result.stderr,
        )
    return result


def _render_remote_bootstrap_script(spec: ColabJobSpec) -> str:
    """Render the Python script sent to `colab exec` to launch a Shard."""
    remote_command = list(build_remote_runner_command(spec))
    return "\n".join(
        [
            "from pathlib import Path",
            "import subprocess",
            "import sys",
            "",
            f"REPO_URL = {spec.repo_url!r}",
            f"GIT_REF = {spec.git_ref!r}",
            f"REPO_DIR = Path({spec.remote_repo_dir!r})",
            f"DRIVE_MOUNT_PATH = Path({spec.drive_mount_path!r})",
            f"DRIVE_OUTPUT_DIR = Path({spec.drive_output_dir!r})",
            f"RUNNER_COMMAND = {remote_command!r}",
            "",
            # Colab kernels drop output that child processes inherit, so relay it.
            "def run_relayed(command, cwd=None):",
            "    process = subprocess.Popen(",
            "        command,",
            "        cwd=cwd,",
            "        stdout=subprocess.PIPE,",
            "        stderr=subprocess.STDOUT,",
            "        text=True,",
            "    )",
            "    for line in process.stdout:",
            "        print(line, end='', flush=True)",
            "    if process.wait() != 0:",
            "        raise subprocess.CalledProcessError(process.returncode, command)",
            "",
            # `colab drivemount` exits 0 on failure; without this check, outputs would
            # land on the ephemeral VM disk and vanish with the session.
            "if not DRIVE_MOUNT_PATH.is_mount():",
            "    raise SystemExit(f'Google Drive is not mounted at {DRIVE_MOUNT_PATH}')",
            "if not (REPO_DIR / '.git').exists():",
            "    run_relayed(['git', 'clone', REPO_URL, str(REPO_DIR)])",
            "else:",
            "    run_relayed(['git', 'fetch', '--tags', 'origin'], cwd=str(REPO_DIR))",
            "run_relayed(['git', 'checkout', GIT_REF], cwd=str(REPO_DIR))",
            "branch_check = subprocess.run(",
            "    ['git', 'symbolic-ref', '--quiet', 'HEAD'],",
            "    cwd=str(REPO_DIR),",
            "    check=False,",
            ")",
            "if branch_check.returncode == 0:",
            "    run_relayed(",
            "        ['git', 'pull', '--ff-only', 'origin', GIT_REF],",
            "        cwd=str(REPO_DIR),",
            "    )",
            "run_relayed([sys.executable, '-m', 'pip', 'install', '-q', '-e', str(REPO_DIR)])",
            "DRIVE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)",
            "run_relayed(RUNNER_COMMAND, cwd=str(REPO_DIR))",
            "",
        ]
    )


@dataclass(frozen=True)
class SubmitResult:
    """Structured result returned after submitting a Colab Job."""

    session_name: str
    gpu: ColabGpu
    seeds: tuple[int, ...]
    drive_output_dir: str
    resume: bool
    remote_command: tuple[str, ...]
    executed_commands: tuple[tuple[str, ...], ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize this result to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class SessionStatus:
    """Parsed status entry for one active Colab session."""

    name: str
    endpoint: str
    hardware: str
    shape: str
    variant: str
    status: str | None = None
    last_execution: str | None = None


@dataclass(frozen=True)
class StatusResult:
    """Structured result returned by `colab status`."""

    sessions: tuple[SessionStatus, ...]
    raw_output: str
    executed_commands: tuple[tuple[str, ...], ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize this result to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class StopResult:
    """Structured result returned by `colab stop`."""

    session_name: str | None
    stopped_all: bool
    raw_output: str
    executed_commands: tuple[tuple[str, ...], ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize this result to a JSON-compatible dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class FetchResult:
    """Structured result returned after syncing JSON metrics from Google Drive."""

    session_name: str
    drive_output_dir: str
    local_dir: str
    downloaded_files: tuple[str, ...]
    skipped_entries: tuple[str, ...]
    executed_commands: tuple[tuple[str, ...], ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize this result to a JSON-compatible dictionary."""
        return asdict(self)


def _validate_remote_entry(entry: str) -> str:
    """Validate a single entry returned by `colab ls` against path traversal."""
    name = entry.rstrip("/")
    if not name or name in {".", ".."} or "/" in name or "\\" in name:
        raise ValueError(f"unsafe remote entry: {entry!r}")
    return entry


def _parse_ls_entries(stdout: str) -> tuple[str, ...]:
    """Parse entry lines emitted by `google-colab-cli`'s `colab ls`."""
    entries: list[str] = []
    for raw_line in stdout.splitlines():
        entry = raw_line.strip()
        if not entry or entry.startswith("[colab]"):
            continue
        entries.append(_validate_remote_entry(entry))
    return tuple(entries)


def _parse_status_output(stdout: str) -> tuple[SessionStatus, ...]:
    """Parse output lines emitted by `google-colab-cli`'s `colab status`."""
    sessions: list[SessionStatus] = []
    for raw_line in stdout.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("[colab]"):
            continue
        match = _STATUS_LINE_RE.match(stripped)
        if match is not None:
            status_raw = match.group("status")
            sessions.append(
                SessionStatus(
                    name=match.group("name").strip(),
                    endpoint=match.group("endpoint").strip(),
                    hardware=match.group("hardware").strip(),
                    shape=match.group("shape").strip(),
                    variant=match.group("variant").strip(),
                    status=status_raw.strip() if status_raw is not None else None,
                )
            )
            continue
        if sessions and stripped.startswith("Last Execution:"):
            prev = sessions[-1]
            detail = stripped.removeprefix("Last Execution:").strip()
            sessions[-1] = SessionStatus(
                name=prev.name,
                endpoint=prev.endpoint,
                hardware=prev.hardware,
                shape=prev.shape,
                variant=prev.variant,
                status=prev.status,
                last_execution=detail,
            )
    return tuple(sessions)


class ColabJobLauncher:
    """Launch and manage Colab Jobs through an injected CommandExecutor."""

    def __init__(self, executor: CommandExecutor, *, colab_bin: str = "colab") -> None:
        if not colab_bin or not colab_bin.strip():
            raise ValueError("colab_bin must be non-empty")
        self._executor = executor
        self._colab_bin = colab_bin

    def _run_checked(
        self,
        args: tuple[str, ...],
        *,
        input_text: str | None = None,
        cwd: str | None = None,
        stream_output: bool = False,
    ) -> CommandResult:
        result = self._executor.run(
            args,
            input_text=input_text,
            cwd=cwd,
            stream_output=stream_output,
        )
        if result.returncode != 0:
            raise ColabCommandError(
                command=args,
                returncode=result.returncode,
                stdout=result.stdout,
                stderr=result.stderr,
            )
        return result

    def submit(self, spec: ColabJobSpec) -> SubmitResult:
        """Provision a Colab session, mount Drive, and start the Shard runner."""
        session = spec.resolved_session_name
        new_cmd = (self._colab_bin, "new", "-s", session, "--gpu", spec.gpu)
        mount_cmd = (
            self._colab_bin,
            "drivemount",
            "-s",
            session,
            spec.drive_mount_path,
        )
        exec_cmd = (self._colab_bin, "exec", "-s", session, "--timeout", "0")
        bootstrap_script = _render_remote_bootstrap_script(spec)

        self._run_checked(new_cmd)
        self._run_checked(mount_cmd, stream_output=True)
        self._run_checked(exec_cmd, input_text=bootstrap_script, stream_output=True)

        return SubmitResult(
            session_name=session,
            gpu=spec.gpu,
            seeds=spec.seeds,
            drive_output_dir=spec.drive_output_dir,
            resume=spec.resume,
            remote_command=build_remote_runner_command(spec),
            executed_commands=(new_cmd, mount_cmd, exec_cmd),
        )

    def status(self, session_name: str | None = None) -> StatusResult:
        """Query active Colab session status."""
        if session_name is not None:
            _validate_session_name(session_name)
            cmd: tuple[str, ...] = (self._colab_bin, "status", "-s", session_name)
        else:
            cmd = (self._colab_bin, "status")
        result = self._run_checked(cmd)
        return StatusResult(
            sessions=_parse_status_output(result.stdout),
            raw_output=result.stdout,
            executed_commands=(cmd,),
        )

    def stop(
        self,
        *,
        session_name: str | None = None,
        stop_all: bool = False,
    ) -> StopResult:
        """Terminate one Colab session, the default session, or all active sessions."""
        if stop_all and session_name is not None:
            raise ValueError("cannot specify both session_name and stop_all=True")
        if stop_all:
            cmd: tuple[str, ...] = (self._colab_bin, "stop", "--all")
        elif session_name is not None:
            _validate_session_name(session_name)
            cmd = (self._colab_bin, "stop", "-s", session_name)
        else:
            cmd = (self._colab_bin, "stop")
        result = self._run_checked(cmd)
        return StopResult(
            session_name=session_name,
            stopped_all=stop_all,
            raw_output=result.stdout,
            executed_commands=(cmd,),
        )

    def _fetch_directory(
        self,
        *,
        session_name: str,
        remote_dir: str,
        local_dir: Path,
        rel_prefix: str,
        executed: list[tuple[str, ...]],
        downloaded: list[str],
        skipped: list[str],
    ) -> None:
        ls_cmd = (self._colab_bin, "ls", "-s", session_name, remote_dir)
        executed.append(ls_cmd)
        entries = _parse_ls_entries(self._run_checked(ls_cmd).stdout)

        for entry in sorted(entries):
            if entry.endswith("/"):
                dir_name = entry.rstrip("/")
                if dir_name == "checkpoints":
                    skipped.append(f"{rel_prefix}{entry}")
                    continue
                self._fetch_directory(
                    session_name=session_name,
                    remote_dir=f"{remote_dir}/{dir_name}",
                    local_dir=local_dir / dir_name,
                    rel_prefix=f"{rel_prefix}{entry}",
                    executed=executed,
                    downloaded=downloaded,
                    skipped=skipped,
                )
                continue
            if entry.endswith(".json") and not entry.startswith("."):
                local_dir.mkdir(parents=True, exist_ok=True)
                remote_path = f"{remote_dir}/{entry}"
                local_path = local_dir / entry
                dl_cmd = (
                    self._colab_bin,
                    "download",
                    "-s",
                    session_name,
                    remote_path,
                    str(local_path),
                )
                executed.append(dl_cmd)
                self._run_checked(dl_cmd)
                downloaded.append(str(local_path))
                continue
            skipped.append(f"{rel_prefix}{entry}")

    def fetch(
        self,
        *,
        session_name: str,
        drive_output_dir: str = DEFAULT_DRIVE_OUTPUT_DIR,
        local_dir: Path,
    ) -> FetchResult:
        """Recursively download JSON metrics from Google Drive, skipping checkpoints."""
        _validate_session_name(session_name)
        remote_root = str(_validate_posix_abs_path(drive_output_dir, field_name="drive_output_dir"))
        target_root = Path(local_dir)
        executed: list[tuple[str, ...]] = []
        downloaded: list[str] = []
        skipped: list[str] = []

        self._fetch_directory(
            session_name=session_name,
            remote_dir=remote_root,
            local_dir=target_root,
            rel_prefix="",
            executed=executed,
            downloaded=downloaded,
            skipped=skipped,
        )

        return FetchResult(
            session_name=session_name,
            drive_output_dir=remote_root,
            local_dir=str(target_root),
            downloaded_files=tuple(downloaded),
            skipped_entries=tuple(skipped),
            executed_commands=tuple(executed),
        )
