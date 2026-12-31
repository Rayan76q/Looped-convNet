"""Subprocess adapter implementing CommandExecutor for google-colab-cli."""

from __future__ import annotations

import subprocess
from collections.abc import Sequence

from looped_convnext.types import CommandResult


class SubprocessCommandExecutor:
    """Execute external CLI commands through subprocess.run."""

    def run(
        self,
        args: Sequence[str],
        *,
        input_text: str | None = None,
        cwd: str | None = None,
        stream_output: bool = False,
    ) -> CommandResult:
        command = tuple(args)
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
