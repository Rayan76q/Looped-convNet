"""Local directory artifact store with atomic, fsynced JSON and checkpoint writes."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any, BinaryIO, cast

import torch


def _atomic_write(target: Path, writer: Callable[[BinaryIO], None]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.stem}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            writer(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


class LocalArtifactStore:
    """Persist per-Run JSON metrics and checkpoints under a local or Drive root."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.metrics_dir = self.root / "metrics"
        self.checkpoints_dir = self.root / "checkpoints"

    def metrics_path(self, run_id: str) -> Path:
        return self.metrics_dir / f"{run_id}.json"

    def checkpoint_path(self, run_id: str) -> Path:
        return self.checkpoints_dir / f"{run_id}.pt"

    def save_metrics(self, run_id: str, payload: dict[str, Any]) -> None:
        def _write(handle: BinaryIO) -> None:
            encoded = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
            handle.write(encoded.encode("utf-8"))

        _atomic_write(self.metrics_path(run_id), _write)

    def load_metrics(self, run_id: str) -> dict[str, Any]:
        with self.metrics_path(run_id).open("r", encoding="utf-8") as handle:
            return cast(dict[str, Any], json.load(handle))

    def save_checkpoint(self, run_id: str, payload: dict[str, Any]) -> None:
        _atomic_write(self.checkpoint_path(run_id), lambda handle: torch.save(payload, handle))

    def load_checkpoint(self, run_id: str) -> dict[str, Any]:
        return cast(
            dict[str, Any],
            torch.load(self.checkpoint_path(run_id), map_location="cpu", weights_only=True),
        )
