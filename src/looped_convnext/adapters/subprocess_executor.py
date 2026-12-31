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
    ) -> CommandResult:
        command = tuple(args)
        completed = subprocess.run(
            list(command),
            input=input_text,
            text=True,
            capture_output=True,
            check=False,
        )
        return CommandResult(
            args=command,
            returncode=completed.returncode,
            stdout=completed.stdout,
            stderr=completed.stderr,
        )
