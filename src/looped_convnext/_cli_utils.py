"""Shared CSV argument parsing helpers for CLI entrypoints."""

from __future__ import annotations


def parse_csv_strings(raw: str, *, field_name: str) -> tuple[str, ...]:
    """Parse a comma-separated string list while rejecting empty entries."""
    if not raw or not raw.strip():
        raise ValueError(f"{field_name} must be non-empty")
    parts = [part.strip() for part in raw.split(",")]
    if any(not part for part in parts):
        raise ValueError(f"{field_name} contains an empty entry: {raw!r}")
    return tuple(parts)


def parse_csv_ints(raw: str, *, field_name: str) -> tuple[int, ...]:
    """Parse a comma-separated integer list."""
    parts = parse_csv_strings(raw, field_name=field_name)
    values: list[int] = []
    for part in parts:
        try:
            values.append(int(part))
        except ValueError as exc:
            raise ValueError(f"{field_name} entries must be integers, got {part!r}") from exc
    return tuple(values)
