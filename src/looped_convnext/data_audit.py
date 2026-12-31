"""Automated dataset auditing across nested stratified Sample Size splits."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence, Sized
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch.utils.data import Dataset

from looped_convnext.adapters.datasets import ImageSplitDataset
from looped_convnext.types import DatasetAdapter, DatasetSplitBundle


@dataclass(frozen=True)
class AuditCheckResult:
    """Outcome of a single automated data-audit check."""

    name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class DataAuditReport:
    """Structured result emitted by audit_dataset."""

    dataset: str
    sample_sizes: tuple[int, ...]
    seeds: tuple[int, ...]
    passed: bool
    checks: tuple[AuditCheckResult, ...]
    class_counts_by_size: dict[int, dict[int, int]]

    def to_dict(self) -> dict[str, Any]:
        """Serialize the audit report into JSON-compatible primitives."""
        return {
            "dataset": self.dataset,
            "sample_sizes": list(self.sample_sizes),
            "seeds": list(self.seeds),
            "passed": self.passed,
            "checks": [
                {"name": check.name, "passed": check.passed, "detail": check.detail}
                for check in self.checks
            ],
            "class_counts_by_size": {
                str(size): {str(cls): count for cls, count in counts.items()}
                for size, counts in self.class_counts_by_size.items()
            },
        }


def _dataset_len(dataset: Dataset[Any]) -> int:
    if not isinstance(dataset, Sized):
        raise TypeError("dataset must implement __len__")
    return len(dataset)


def _extract_labels(dataset: Dataset[Any]) -> NDArray[np.int64]:
    if isinstance(dataset, ImageSplitDataset):
        return dataset.labels_array()
    length = _dataset_len(dataset)
    values: list[int] = []
    for idx in range(length):
        _, label = dataset[idx]
        if isinstance(label, torch.Tensor):
            values.append(int(label.item()))
        else:
            values.append(int(label))
    return np.asarray(values, dtype=np.int64)


def _extract_fingerprints(dataset: Dataset[Any]) -> frozenset[bytes]:
    if isinstance(dataset, ImageSplitDataset):
        return dataset.image_fingerprints()
    length = _dataset_len(dataset)
    digests: set[bytes] = set()
    for idx in range(length):
        image, _ = dataset[idx]
        tensor = image if isinstance(image, torch.Tensor) else torch.as_tensor(image)
        raw = tensor.detach().cpu().contiguous().numpy().tobytes()
        digests.add(hashlib.blake2b(raw, digest_size=16).digest())
    return frozenset(digests)


def _extract_source_ids(dataset: Dataset[Any]) -> frozenset[str] | None:
    if isinstance(dataset, ImageSplitDataset):
        return frozenset(dataset.source_ids_tuple())
    return None


def _class_count_map(labels: NDArray[np.int64], num_classes: int) -> dict[int, int]:
    bincount = np.bincount(labels, minlength=num_classes)
    return {cls: int(bincount[cls]) for cls in range(num_classes)}


def _validate_audit_args(
    sample_sizes: Sequence[int],
    seeds: Sequence[int],
    max_duplicate_images: int,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    sizes = tuple(int(size) for size in sample_sizes)
    seed_tuple = tuple(int(seed) for seed in seeds)
    if not sizes:
        raise ValueError("sample_sizes must be non-empty")
    if any(size <= 0 for size in sizes):
        raise ValueError(f"sample_sizes must be positive, got {sizes}")
    if any(sizes[i] >= sizes[i + 1] for i in range(len(sizes) - 1)):
        raise ValueError(f"sample_sizes must be strictly increasing, got {sizes}")
    if not seed_tuple:
        raise ValueError("seeds must be non-empty")
    if len(set(seed_tuple)) != len(seed_tuple):
        raise ValueError(f"seeds must be unique, got {seed_tuple}")
    if max_duplicate_images < 0:
        raise ValueError(f"max_duplicate_images must be >= 0, got {max_duplicate_images}")
    return sizes, seed_tuple


def _resolve_full_pool_size(adapter: DatasetAdapter, max_requested: int) -> int:
    pool_size = getattr(adapter, "train_pool_size", None)
    if isinstance(pool_size, int) and pool_size >= max_requested:
        return pool_size
    return max_requested


def audit_dataset(
    adapter: DatasetAdapter,
    *,
    sample_sizes: Sequence[int],
    seeds: Sequence[int],
    dataset_name: str = "dataset",
    max_duplicate_images: int = 0,
) -> DataAuditReport:
    """Run class-balance, nesting, lockout, disjointness, and pairing checks."""
    sizes, seed_tuple = _validate_audit_args(sample_sizes, seeds, max_duplicate_images)
    full_pool_size = _resolve_full_pool_size(adapter, sizes[-1])

    pilot_bundle = adapter.load_splits(sample_size=sizes[0], seed=seed_tuple[0], mode="pilot")
    pilot_ok = pilot_bundle.test is None
    pilot_check = AuditCheckResult(
        name="pilot_test_lockout",
        passed=pilot_ok,
        detail=(
            "Pilot mode returned test=None."
            if pilot_ok
            else "Pilot mode returned a non-None test split."
        ),
    )

    bundles: dict[tuple[int, int], DatasetSplitBundle] = {}
    for seed in seed_tuple:
        for size in sizes:
            bundles[(seed, size)] = adapter.load_splits(
                sample_size=size,
                seed=seed,
                mode="sweep",
            )

    full_bundle = (
        bundles[(seed_tuple[0], sizes[-1])]
        if sizes[-1] == full_pool_size
        else adapter.load_splits(sample_size=full_pool_size, seed=seed_tuple[0], mode="sweep")
    )
    num_classes = full_bundle.num_classes
    full_train_labels = _extract_labels(full_bundle.train)
    full_counts = np.bincount(full_train_labels, minlength=num_classes)
    full_total = float(full_train_labels.size)
    proportions = full_counts / full_total if full_total > 0 else np.zeros(num_classes)

    balance_issues: list[str] = []
    class_counts_by_size: dict[int, dict[int, int]] = {}
    for seed in seed_tuple:
        for size in sizes:
            labels = _extract_labels(bundles[(seed, size)].train)
            counts = _class_count_map(labels, num_classes)
            if seed == seed_tuple[0]:
                class_counts_by_size[size] = counts
            for cls in range(num_classes):
                expected = size * float(proportions[cls])
                if abs(counts[cls] - expected) >= 1.0 + 1e-9:
                    balance_issues.append(
                        f"seed={seed} size={size} class={cls}: "
                        f"count={counts[cls]} expected={expected:.2f}"
                    )
    balance_check = AuditCheckResult(
        name="class_balance",
        passed=not balance_issues,
        detail=(
            "All subsets stay within one sample per class of full training proportions."
            if not balance_issues
            else "; ".join(balance_issues[:5])
        ),
    )

    nesting_issues: list[str] = []
    for seed in seed_tuple:
        repeated = adapter.load_splits(sample_size=sizes[0], seed=seed, mode="sweep")
        if repeated.train_indices != bundles[(seed, sizes[0])].train_indices:
            nesting_issues.append(f"seed={seed} size={sizes[0]} indices not deterministic")
        prev_indices: tuple[int, ...] | None = None
        for size in sizes:
            current = bundles[(seed, size)].train_indices
            if current is None:
                nesting_issues.append(f"seed={seed} size={size} missing train_indices")
                continue
            if len(set(current)) != size:
                nesting_issues.append(f"seed={seed} size={size} contains duplicate train_indices")
            if prev_indices is not None and not (set(prev_indices) < set(current)):
                nesting_issues.append(
                    f"seed={seed} size={size} does not strictly contain previous subset"
                )
            prev_indices = current
    nesting_check = AuditCheckResult(
        name="nested_inclusion",
        passed=not nesting_issues,
        detail=(
            "All seeds reproduce deterministically and nest strictly across Sample Sizes."
            if not nesting_issues
            else "; ".join(nesting_issues[:5])
        ),
    )

    disjoint_issues: list[str] = []
    if full_bundle.test is None:
        disjoint_issues.append("Sweep mode returned test=None")
    else:
        split_pairs = [
            ("train", "val", full_bundle.train, full_bundle.val),
            ("train", "test", full_bundle.train, full_bundle.test),
            ("val", "test", full_bundle.val, full_bundle.test),
        ]
        for name_a, name_b, ds_a, ds_b in split_pairs:
            ids_a = _extract_source_ids(ds_a)
            ids_b = _extract_source_ids(ds_b)
            if ids_a is not None and ids_b is not None:
                id_overlap = len(ids_a & ids_b)
                if id_overlap > 0:
                    disjoint_issues.append(
                        f"{name_a}/{name_b} share {id_overlap} source identifiers"
                    )
            fp_overlap = len(_extract_fingerprints(ds_a) & _extract_fingerprints(ds_b))
            if fp_overlap > max_duplicate_images:
                disjoint_issues.append(
                    f"{name_a}/{name_b} share {fp_overlap} duplicate images "
                    f"(limit {max_duplicate_images})"
                )
    disjoint_check = AuditCheckResult(
        name="split_disjointness",
        passed=not disjoint_issues,
        detail=(
            "Train, val, and test splits are disjoint within duplicate tolerance."
            if not disjoint_issues
            else "; ".join(disjoint_issues[:5])
        ),
    )

    pairing_issues: list[str] = []
    ref_bundle = bundles[(seed_tuple[0], sizes[0])]
    ref_val_labels = _extract_labels(ref_bundle.val)
    ref_val_fps = _extract_fingerprints(ref_bundle.val)
    ref_test_labels = _extract_labels(ref_bundle.test) if ref_bundle.test is not None else None
    ref_test_fps = _extract_fingerprints(ref_bundle.test) if ref_bundle.test is not None else None

    for seed in seed_tuple:
        for size in sizes:
            bundle = bundles[(seed, size)]
            if not np.array_equal(_extract_labels(bundle.val), ref_val_labels):
                pairing_issues.append(f"val labels differ at seed={seed} size={size}")
            if _extract_fingerprints(bundle.val) != ref_val_fps:
                pairing_issues.append(f"val images differ at seed={seed} size={size}")
            if bundle.test is None:
                pairing_issues.append(f"test split missing at seed={seed} size={size}")
            else:
                if ref_test_labels is not None and not np.array_equal(
                    _extract_labels(bundle.test), ref_test_labels
                ):
                    pairing_issues.append(f"test labels differ at seed={seed} size={size}")
                if ref_test_fps is not None and _extract_fingerprints(bundle.test) != ref_test_fps:
                    pairing_issues.append(f"test images differ at seed={seed} size={size}")

    for size in sizes:
        if size >= full_pool_size:
            continue
        for i, seed_a in enumerate(seed_tuple):
            idx_a = bundles[(seed_a, size)].train_indices
            for seed_b in seed_tuple[i + 1 :]:
                idx_b = bundles[(seed_b, size)].train_indices
                if idx_a is None or idx_b is None or set(idx_a) == set(idx_b):
                    pairing_issues.append(
                        f"size={size} seeds {seed_a} and {seed_b} drew identical subsets"
                    )
    pairing_check = AuditCheckResult(
        name="cross_seed_pairing",
        passed=not pairing_issues,
        detail=(
            "Seeds draw distinct subsets while sharing identical val and test splits."
            if not pairing_issues
            else "; ".join(pairing_issues[:5])
        ),
    )

    checks = (pilot_check, balance_check, nesting_check, disjoint_check, pairing_check)
    return DataAuditReport(
        dataset=dataset_name,
        sample_sizes=sizes,
        seeds=seed_tuple,
        passed=all(check.passed for check in checks),
        checks=checks,
        class_counts_by_size=class_counts_by_size,
    )
