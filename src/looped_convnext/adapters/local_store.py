"""Local directory artifact store with atomic JSON and checkpoint writes."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, cast

import torch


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

    def has_metrics(self, run_id: str) -> bool:
        return self.metrics_path(run_id).is_file()

    def save_metrics(self, run_id: str, payload: dict[str, Any]) -> None:
        self.metrics_dir.mkdir(parents=True, exist_ok=True)
        target = self.metrics_path(run_id)
        fd, tmp_name = tempfile.mkstemp(dir=self.metrics_dir, prefix=f".{run_id}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2, sort_keys=True)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, target)
        except BaseException:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    def load_metrics(self, run_id: str) -> dict[str, Any]:
        target = self.metrics_path(run_id)
        with target.open("r", encoding="utf-8") as handle:
            return cast(dict[str, Any], json.load(handle))

    def save_checkpoint(self, run_id: str, payload: dict[str, Any]) -> None:
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        target = self.checkpoint_path(run_id)
        fd, tmp_name = tempfile.mkstemp(
            dir=self.checkpoints_dir, prefix=f".{run_id}.", suffix=".tmp"
        )
        os.close(fd)
        try:
            torch.save(payload, tmp_name)
            os.replace(tmp_name, target)
        except BaseException:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    def load_checkpoint(self, run_id: str) -> dict[str, Any]:
        target = self.checkpoint_path(run_id)
        return cast(dict[str, Any], torch.load(target, map_location="cpu", weights_only=True))
