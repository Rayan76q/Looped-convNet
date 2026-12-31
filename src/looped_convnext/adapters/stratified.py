"""Deterministic nested stratified Sample Size indexing utilities."""

from __future__ import annotations

import heapq

import numpy as np
from numpy.typing import NDArray


def nested_stratified_indices(
    labels: NDArray[np.int64],
    *,
    sample_size: int,
    seed: int,
) -> NDArray[np.int64]:
    """Select nested stratified indices using Tijdeman's quota algorithm.

    Guarantees exact prefix inclusion across Sample Sizes for a given seed and
    keeps every class count within one sample of its exact proportional quota.
    """
    if labels.ndim != 1 or labels.size == 0:
        raise ValueError("labels must be a non-empty 1-D array")
    total = int(labels.size)
    if not 1 <= sample_size <= total:
        raise ValueError(f"sample_size must be in [1, {total}], got {sample_size}")

    rng = np.random.default_rng(seed)
    classes = np.unique(labels)
    num_classes = int(classes.size)
    tie_ranks = rng.permutation(num_classes).tolist()

    permuted_pools: list[NDArray[np.int64]] = []
    counts: list[int] = []
    for cls in classes:
        cls_indices = np.flatnonzero(labels == cls).astype(np.int64, copy=False)
        rng.shuffle(cls_indices)
        permuted_pools.append(cls_indices)
        counts.append(int(cls_indices.size))

    selected_counts = [0] * num_classes
    waiting: list[tuple[int, int, int]] = [
        (1, int(tie_ranks[pos]), pos) for pos in range(num_classes) if counts[pos] > 0
    ]
    heapq.heapify(waiting)
    ready: list[tuple[float, int, int]] = []
    selected = np.empty(sample_size, dtype=np.int64)

    for draw in range(1, sample_size + 1):
        while waiting and waiting[0][0] <= draw:
            _, rank, pos = heapq.heappop(waiting)
            deadline = (selected_counts[pos] + 1) / counts[pos]
            heapq.heappush(ready, (deadline, rank, pos))
        _, rank, pos = heapq.heappop(ready)
        taken = selected_counts[pos]
        selected[draw - 1] = permuted_pools[pos][taken]
        taken += 1
        selected_counts[pos] = taken
        if taken < counts[pos]:
            release_draw = (taken * total) // counts[pos] + 1
            heapq.heappush(waiting, (release_draw, rank, pos))

    return selected


def stratified_train_val_split(
    labels: NDArray[np.int64],
    *,
    val_size: int,
    seed: int = 0,
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Partition indices into strictly disjoint stratified train and val arrays."""
    if labels.ndim != 1 or labels.size < 2:
        raise ValueError("labels must be a 1-D array with at least two elements")
    total = int(labels.size)
    if not 1 <= val_size < total:
        raise ValueError(f"val_size must be in [1, {total - 1}], got {val_size}")

    val_indices = nested_stratified_indices(labels, sample_size=val_size, seed=seed)
    mask = np.ones(total, dtype=bool)
    mask[val_indices] = False
    train_indices = np.flatnonzero(mask).astype(np.int64, copy=False)
    return train_indices, val_indices
