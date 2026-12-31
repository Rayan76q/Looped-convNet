"""Automated dataset auditing across nested stratified Sample Size splits."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch.utils.data import Dataset

from looped_convnext.types import AuditableSplit, DatasetAdapter, dataset_len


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


@dataclass(frozen=True)
class _SplitInspection:
    length: int
    labels: NDArray[np.int64]
    fingerprints: tuple[bytes, ...]
    source_ids: tuple[str, ...] | None


def _inspect_split(dataset: Dataset[Any], *, include_fingerprints: bool = True) -> _SplitInspection:
    if isinstance(dataset, AuditableSplit):
        labels = dataset.labels_array()
        fps = dataset.ordered_fingerprints() if include_fingerprints else ()
        return _SplitInspection(
            length=len(dataset),
            labels=labels,
            fingerprints=fps,
            source_ids=dataset.source_ids_tuple(),
        )
    length = dataset_len(dataset)
    label_values: list[int] = []
    digests: list[bytes] = []
    for idx in range(length):
        image, label = dataset[idx]
        if isinstance(label, torch.Tensor):
            label_values.append(int(label.item()))
        else:
            label_values.append(int(label))
        if include_fingerprints:
            tensor = image if isinstance(image, torch.Tensor) else torch.as_tensor(image)
            raw = tensor.detach().cpu().contiguous().numpy().tobytes()
            digests.append(hashlib.blake2b(raw, digest_size=16).digest())
    return _SplitInspection(
        length=length,
        labels=np.asarray(label_values, dtype=np.int64),
        fingerprints=tuple(digests),
        source_ids=None,
    )


def _class_count_map(labels: NDArray[np.int64], num_classes: int) -> dict[int, int]:
    bincount = np.bincount(labels, minlength=num_classes)
    return {cls: int(bincount[cls]) for cls in range(num_classes)}


def _validate_audit_args(
    sample_sizes: Sequence[int],
    seeds: Sequence[int],
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    sizes = tuple(int(size) for size in sample_sizes)
    seed_tuple = tuple(int(seed) for seed in seeds)
    if len(sizes) < 2:
        raise ValueError(f"sample_sizes must contain at least 2 sizes, got {sizes}")
    if any(size <= 0 for size in sizes):
        raise ValueError(f"sample_sizes must be positive, got {sizes}")
    if any(sizes[i] >= sizes[i + 1] for i in range(len(sizes) - 1)):
        raise ValueError(f"sample_sizes must be strictly increasing, got {sizes}")
    if len(seed_tuple) < 2:
        raise ValueError(f"seeds must contain at least 2 unique seeds, got {seed_tuple}")
    if len(set(seed_tuple)) != len(seed_tuple):
        raise ValueError(f"seeds must be unique, got {seed_tuple}")
    return sizes, seed_tuple


def audit_dataset(
    adapter: DatasetAdapter,
    *,
    sample_sizes: Sequence[int],
    seeds: Sequence[int],
    dataset_name: str = "dataset",
) -> DataAuditReport:
    """Run class-balance, nesting, lockout, disjointness, and pairing checks."""
    sizes, seed_tuple = _validate_audit_args(sample_sizes, seeds)

    pilot_issues: list[str] = []
    nesting_issues: list[str] = []
    pairing_issues: list[str] = []
    balance_issues: list[str] = []
    disjoint_issues: list[str] = []

    indices_by_seed_size: dict[tuple[int, int], tuple[int, ...] | None] = {}
    counts_by_seed_size: dict[tuple[int, int], dict[int, int]] = {}
    class_counts_by_size: dict[int, dict[int, int]] = {}

    ref_val_labels: NDArray[np.int64] | None = None
    ref_val_fps: tuple[bytes, ...] | None = None
    ref_test_labels: NDArray[np.int64] | None = None
    ref_test_fps: tuple[bytes, ...] | None = None
    num_classes: int | None = None
    observed_pool_size: int | None = None
    pool_size_consistent = True

    for seed in seed_tuple:
        prev_indices: tuple[int, ...] | None = None
        for size in sizes:
            bundle = adapter.load_splits(sample_size=size, seed=seed, mode="sweep")
            num_classes = bundle.num_classes if num_classes is None else num_classes
            if bundle.train_pool_size is None:
                pool_size_consistent = False
            elif observed_pool_size is None:
                observed_pool_size = bundle.train_pool_size
            elif bundle.train_pool_size != observed_pool_size:
                pool_size_consistent = False

            current = bundle.train_indices
            indices_by_seed_size[(seed, size)] = current
            train_info = _inspect_split(bundle.train, include_fingerprints=False)
            counts = _class_count_map(train_info.labels, num_classes)
            counts_by_seed_size[(seed, size)] = counts
            if seed == seed_tuple[0]:
                class_counts_by_size[size] = counts

            if train_info.length != size:
                nesting_issues.append(
                    f"seed={seed} size={size} train length={train_info.length} expected={size}"
                )
            if current is None:
                nesting_issues.append(f"seed={seed} size={size} missing train_indices")
            else:
                if len(current) != size:
                    nesting_issues.append(
                        f"seed={seed} size={size} train_indices length={len(current)} "
                        f"expected={size}"
                    )
                if len(set(current)) != len(current):
                    nesting_issues.append(
                        f"seed={seed} size={size} contains duplicate train_indices"
                    )
                if prev_indices is not None and not (set(prev_indices) < set(current)):
                    nesting_issues.append(
                        f"seed={seed} size={size} does not strictly contain previous subset"
                    )
                prev_indices = current

            val_info = _inspect_split(bundle.val, include_fingerprints=True)
            if ref_val_labels is None or ref_val_fps is None:
                ref_val_labels = val_info.labels
                ref_val_fps = val_info.fingerprints
            else:
                if not np.array_equal(val_info.labels, ref_val_labels):
                    pairing_issues.append(f"val labels differ at seed={seed} size={size}")
                if val_info.fingerprints != ref_val_fps:
                    pairing_issues.append(
                        f"val images differ or reordered at seed={seed} size={size}"
                    )

            if bundle.test is None:
                pairing_issues.append(f"test split missing at seed={seed} size={size}")
            else:
                test_info = _inspect_split(bundle.test, include_fingerprints=True)
                if ref_test_labels is None or ref_test_fps is None:
                    ref_test_labels = test_info.labels
                    ref_test_fps = test_info.fingerprints
                else:
                    if not np.array_equal(test_info.labels, ref_test_labels):
                        pairing_issues.append(f"test labels differ at seed={seed} size={size}")
                    if test_info.fingerprints != ref_test_fps:
                        pairing_issues.append(
                            f"test images differ or reordered at seed={seed} size={size}"
                        )

            repeated = adapter.load_splits(sample_size=size, seed=seed, mode="sweep")
            if repeated.train_indices != current:
                nesting_issues.append(f"seed={seed} size={size} indices not deterministic")

            pilot_bundle = adapter.load_splits(sample_size=size, seed=seed, mode="pilot")
            if pilot_bundle.test is not None:
                pilot_issues.append(
                    f"seed={seed} size={size} pilot mode returned a non-None test split"
                )
            if pilot_bundle.train_indices != current:
                pilot_issues.append(
                    f"seed={seed} size={size} pilot train_indices differ from sweep"
                )
            pilot_val = _inspect_split(pilot_bundle.val, include_fingerprints=True)
            if not np.array_equal(pilot_val.labels, ref_val_labels):
                pilot_issues.append(f"seed={seed} size={size} pilot val labels differ from sweep")
            if pilot_val.fingerprints != ref_val_fps:
                pilot_issues.append(f"seed={seed} size={size} pilot val images differ from sweep")

    assert num_classes is not None
    if not pool_size_consistent or observed_pool_size is None:
        balance_issues.append(
            "DatasetSplitBundle.train_pool_size missing or inconsistent across loads"
        )
        pairing_issues.append(
            "DatasetSplitBundle.train_pool_size missing or inconsistent across loads"
        )
    elif observed_pool_size < sizes[-1]:
        balance_issues.append(
            f"train_pool_size ({observed_pool_size}) smaller than requested max size ({sizes[-1]})"
        )
    else:
        full_bundle = adapter.load_splits(
            sample_size=observed_pool_size,
            seed=seed_tuple[0],
            mode="sweep",
        )
        full_train = _inspect_split(full_bundle.train, include_fingerprints=True)
        full_val = _inspect_split(full_bundle.val, include_fingerprints=True)
        full_counts = np.bincount(full_train.labels, minlength=num_classes)
        full_total = float(full_train.labels.size)
        proportions = full_counts / full_total if full_total > 0 else np.zeros(num_classes)

        for seed in seed_tuple:
            for size in sizes:
                counts = counts_by_seed_size[(seed, size)]
                for cls in range(num_classes):
                    expected = size * float(proportions[cls])
                    if abs(counts[cls] - expected) >= 1.0 + 1e-9:
                        balance_issues.append(
                            f"seed={seed} size={size} class={cls}: "
                            f"count={counts[cls]} expected={expected:.2f}"
                        )

        if full_bundle.test is None:
            disjoint_issues.append("Sweep mode returned test=None")
        else:
            full_test = _inspect_split(full_bundle.test, include_fingerprints=True)
            split_pairs = [
                ("train", "val", full_train, full_val),
                ("train", "test", full_train, full_test),
                ("val", "test", full_val, full_test),
            ]
            for name_a, name_b, info_a, info_b in split_pairs:
                if info_a.source_ids is not None and info_b.source_ids is not None:
                    id_overlap = len(set(info_a.source_ids) & set(info_b.source_ids))
                    if id_overlap > 0:
                        disjoint_issues.append(
                            f"{name_a}/{name_b} share {id_overlap} source identifiers"
                        )
                fp_overlap = len(set(info_a.fingerprints) & set(info_b.fingerprints))
                if fp_overlap > 0:
                    disjoint_issues.append(f"{name_a}/{name_b} share {fp_overlap} duplicate images")

        for size in sizes:
            if size >= observed_pool_size:
                continue
            for i, seed_a in enumerate(seed_tuple):
                idx_a = indices_by_seed_size[(seed_a, size)]
                for seed_b in seed_tuple[i + 1 :]:
                    idx_b = indices_by_seed_size[(seed_b, size)]
                    if idx_a is None or idx_b is None or set(idx_a) == set(idx_b):
                        pairing_issues.append(
                            f"size={size} seeds {seed_a} and {seed_b} drew identical subsets"
                        )

    if not disjoint_issues and (not pool_size_consistent or observed_pool_size is None):
        disjoint_issues.append("Cannot verify full-pool disjointness without train_pool_size")

    checks = (
        AuditCheckResult(
            name="pilot_test_lockout",
            passed=not pilot_issues,
            detail=(
                "All Pilot loads omitted test and matched Sweep train_indices and val."
                if not pilot_issues
                else "; ".join(pilot_issues[:5])
            ),
        ),
        AuditCheckResult(
            name="class_balance",
            passed=not balance_issues,
            detail=(
                "All subsets stay within one sample per class of full training proportions."
                if not balance_issues
                else "; ".join(balance_issues[:5])
            ),
        ),
        AuditCheckResult(
            name="nested_inclusion",
            passed=not nesting_issues,
            detail=(
                "All seeds reproduce deterministically and nest strictly across Sample Sizes."
                if not nesting_issues
                else "; ".join(nesting_issues[:5])
            ),
        ),
        AuditCheckResult(
            name="split_disjointness",
            passed=not disjoint_issues,
            detail=(
                "Train, val, and test splits are strictly disjoint."
                if not disjoint_issues
                else "; ".join(disjoint_issues[:5])
            ),
        ),
        AuditCheckResult(
            name="cross_seed_pairing",
            passed=not pairing_issues,
            detail=(
                "Seeds draw distinct subsets while sharing identical ordered val and test splits."
                if not pairing_issues
                else "; ".join(pairing_issues[:5])
            ),
        ),
    )
    return DataAuditReport(
        dataset=dataset_name,
        sample_sizes=sizes,
        seeds=seed_tuple,
        passed=all(check.passed for check in checks),
        checks=checks,
        class_counts_by_size=class_counts_by_size,
    )
