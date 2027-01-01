"""Local directory artifact store with atomic, fsynced JSON and checkpoint writes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, BinaryIO, cast

import torch

from looped_convnext.adapters._atomic import atomic_write
from looped_convnext.types import StoredJsonRecord, validate_safe_artifact_id


def _reject_nonfinite_json_constant(token: str) -> Any:
    raise ValueError(f"non-finite JSON constant is not allowed: {token!r}")


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    def _write(handle: BinaryIO) -> None:
        encoded = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
        handle.write(encoded.encode("utf-8"))

    atomic_write(path, _write)


def _read_json_object(path: Path, *, label: str) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle, parse_constant=_reject_nonfinite_json_constant)
    if not isinstance(data, dict):
        raise ValueError(f"{label} must contain a JSON object")
    return cast(dict[str, Any], data)


def _is_visible_json(path: Path, root: Path) -> bool:
    if not path.is_file() or path.suffix != ".json" or path.name.startswith("."):
        return False
    rel_parts = path.relative_to(root).parts
    return not any(part.startswith(".") for part in rel_parts)


def _discover_json_files(
    root: Path,
    *,
    subdir_name: str,
    allow_direct_subdir_root: bool = False,
) -> list[Path]:
    if not root.is_dir():
        raise FileNotFoundError(f"artifact directory does not exist: {root}")
    direct_sub = root / subdir_name
    if direct_sub.is_dir():
        candidates = direct_sub.glob("*.json")
    elif allow_direct_subdir_root and root.name == subdir_name:
        candidates = root.glob("*.json")
    else:
        candidates = root.rglob(f"{subdir_name}/*.json")
    resolved = {
        path.resolve() for path in candidates if _is_visible_json(path, root)
    }
    return sorted(resolved)


class LocalArtifactStore:
    """Persist per-Run JSON metrics, checkpoints, reports, and Probes locally or on Drive."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.metrics_dir = self.root / "metrics"
        self.checkpoints_dir = self.root / "checkpoints"
        self.probes_dir = self.root / "probes"

    def metrics_path(self, run_id: str) -> Path:
        return self.metrics_dir / f"{run_id}.json"

    def checkpoint_path(self, run_id: str) -> Path:
        return self.checkpoints_dir / f"{run_id}.pt"

    def report_path(self, name: str) -> Path:
        safe_name = validate_safe_artifact_id(name, label="report name")
        return self.root / f"{safe_name}.json"

    def probe_path(self, probe_id: str) -> Path:
        safe_id = validate_safe_artifact_id(probe_id, label="probe_id")
        return self.probes_dir / f"{safe_id}.json"

    def save_metrics(self, run_id: str, payload: dict[str, Any]) -> None:
        _write_json_atomic(self.metrics_path(run_id), payload)

    def load_metrics(self, run_id: str) -> dict[str, Any]:
        return _read_json_object(self.metrics_path(run_id), label=f"metrics {run_id!r}")

    def has_metrics(self, run_id: str) -> bool:
        path = self.metrics_path(run_id)
        if not path.is_file():
            return False
        try:
            _read_json_object(path, label=f"metrics {run_id!r}")
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError):
            return False
        return True

    def delete_metrics(self, run_id: str) -> None:
        self.metrics_path(run_id).unlink(missing_ok=True)

    def save_checkpoint(self, run_id: str, payload: dict[str, Any]) -> None:
        atomic_write(self.checkpoint_path(run_id), lambda handle: torch.save(payload, handle))

    def load_checkpoint(self, run_id: str) -> dict[str, Any]:
        return cast(
            dict[str, Any],
            torch.load(self.checkpoint_path(run_id), map_location="cpu", weights_only=True),
        )

    def has_checkpoint(self, run_id: str) -> bool:
        return self.checkpoint_path(run_id).is_file()

    def delete_checkpoint(self, run_id: str) -> None:
        self.checkpoint_path(run_id).unlink(missing_ok=True)

    def save_report(self, name: str, payload: dict[str, Any]) -> None:
        _write_json_atomic(self.report_path(name), payload)

    def load_report(self, name: str) -> dict[str, Any]:
        return _read_json_object(self.report_path(name), label=f"report {name!r}")

    def save_probe(self, probe_id: str, payload: dict[str, Any]) -> None:
        _write_json_atomic(self.probe_path(probe_id), payload)

    def load_probe(self, probe_id: str) -> dict[str, Any]:
        return _read_json_object(self.probe_path(probe_id), label=f"probe {probe_id!r}")

    def list_metrics_records(self) -> tuple[StoredJsonRecord, ...]:
        paths = _discover_json_files(self.root.resolve(), subdir_name="metrics")
        return tuple(
            StoredJsonRecord(
                artifact_id=path.stem,
                source=str(path),
                payload=_read_json_object(path, label=f"metrics file {path}"),
            )
            for path in paths
        )

    def list_probe_records(self) -> tuple[StoredJsonRecord, ...]:
        paths = _discover_json_files(
            self.root.resolve(),
            subdir_name="probes",
            allow_direct_subdir_root=True,
        )
        return tuple(
            StoredJsonRecord(
                artifact_id=path.stem,
                source=str(path),
                payload=_read_json_object(path, label=f"probe file {path}"),
            )
            for path in paths
        )

    def save_analysis_file(self, filename: str, data: bytes) -> str:
        safe_name = validate_safe_artifact_id(filename, label="analysis filename")
        target = self.root / safe_name

        def _write(handle: BinaryIO) -> None:
            handle.write(data)

        atomic_write(target, _write)
        return str(target)
