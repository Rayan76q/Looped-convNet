"""Local directory artifact store with atomic, fsynced JSON and checkpoint writes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, BinaryIO, cast

import torch

from looped_convnext.adapters._atomic import atomic_write


def _validate_report_name(name: str) -> str:
    if (
        not name
        or name != name.strip()
        or name.startswith(".")
        or "/" in name
        or "\\" in name
        or ".." in name
    ):
        raise ValueError(f"unsafe report name: {name!r}")
    return name


def _reject_nonfinite_json_constant(token: str) -> Any:
    raise ValueError(f"non-finite JSON constant is not allowed: {token!r}")


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    def _write(handle: BinaryIO) -> None:
        encoded = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
        handle.write(encoded.encode("utf-8"))

    atomic_write(path, _write)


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

    def report_path(self, name: str) -> Path:
        return self.root / f"{_validate_report_name(name)}.json"

    def save_metrics(self, run_id: str, payload: dict[str, Any]) -> None:
        _write_json_atomic(self.metrics_path(run_id), payload)

    def load_metrics(self, run_id: str) -> dict[str, Any]:
        with self.metrics_path(run_id).open("r", encoding="utf-8") as handle:
            return cast(dict[str, Any], json.load(handle))

    def has_metrics(self, run_id: str) -> bool:
        path = self.metrics_path(run_id)
        if not path.is_file():
            return False
        try:
            with path.open("r", encoding="utf-8") as handle:
                parsed = json.load(handle, parse_constant=_reject_nonfinite_json_constant)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError):
            return False
        return isinstance(parsed, dict)

    def save_checkpoint(self, run_id: str, payload: dict[str, Any]) -> None:
        atomic_write(self.checkpoint_path(run_id), lambda handle: torch.save(payload, handle))

    def load_checkpoint(self, run_id: str) -> dict[str, Any]:
        return cast(
            dict[str, Any],
            torch.load(self.checkpoint_path(run_id), map_location="cpu", weights_only=True),
        )

    def delete_checkpoint(self, run_id: str) -> None:
        self.checkpoint_path(run_id).unlink(missing_ok=True)

    def save_report(self, name: str, payload: dict[str, Any]) -> None:
        _write_json_atomic(self.report_path(name), payload)

    def load_report(self, name: str) -> dict[str, Any]:
        with self.report_path(name).open("r", encoding="utf-8") as handle:
            data = json.load(handle, parse_constant=_reject_nonfinite_json_constant)
        if not isinstance(data, dict):
            raise ValueError(f"report {name!r} must contain a JSON object")
        return cast(dict[str, Any], data)
