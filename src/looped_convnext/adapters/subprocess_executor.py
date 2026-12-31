"""Subprocess adapter implementing CommandExecutor for google-colab-cli."""

from __future__ import annotations

import subprocess
from collections.abc import Sequence

from looped_convnext.types import CommandResult


class SubprocessCommandExecutor:
    """Execute external CLI commands as local child processes.

    Set `relay_output=True` inside a notebook kernel, where output that a child
    process inherits is dropped. Terminals need the inherited default so that
    interactive prompts without a trailing newline stay visible.
    """

    def __init__(self, *, relay_output: bool = False) -> None:
        self._relay_output = relay_output

    def run(
        self,
        args: Sequence[str],
        *,
        input_text: str | None = None,
        cwd: str | None = None,
        stream_output: bool = False,
    ) -> CommandResult:
        command = tuple(args)
        if stream_output and self._relay_output:
            return self._run_relayed(command, input_text=input_text, cwd=cwd)
        if stream_output:
            completed = subprocess.run(
                list(command),
                input=input_text,
                text=True,
                cwd=cwd,
                check=False,
            )
            return CommandResult(
                args=command,
                returncode=completed.returncode,
                stdout="",
                stderr="",
            )
        completed = subprocess.run(
            list(command),
            input=input_text,
            text=True,
            cwd=cwd,
            capture_output=True,
            check=False,
        )
        return CommandResult(
            args=command,
            returncode=completed.returncode,
            stdout=completed.stdout or "",
            stderr=completed.stderr or "",
        )

    def _run_relayed(
        self,
        command: tuple[str, ...],
        *,
        input_text: str | None,
        cwd: str | None,
    ) -> CommandResult:
        if input_text is not None:
            raise ValueError("relay_output does not support input_text")
        lines: list[str] = []
        with subprocess.Popen(
            list(command),
            cwd=cwd,
            text=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        ) as process:
            assert process.stdout is not None
            for line in process.stdout:
                print(line, end="", flush=True)
                lines.append(line)
        return CommandResult(
            args=command,
            returncode=process.returncode,
            stdout="".join(lines),
            stderr="",
        )
