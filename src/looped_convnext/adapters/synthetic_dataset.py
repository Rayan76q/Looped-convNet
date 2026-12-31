"""In-memory synthetic dataset adapter for fast CPU seam tests."""

from __future__ import annotations

import numpy as np
import torch
from numpy.typing import NDArray
from torch.utils.data import TensorDataset

from looped_convnext.adapters.stratified import nested_stratified_indices
from looped_convnext.types import DatasetSplitBundle, RunMode


class SyntheticDatasetAdapter:
    """Seeded in-memory RGB dataset implementing the DatasetAdapter protocol."""

    def __init__(
        self,
        *,
        image_size: int = 64,
        num_classes: int = 9,
        train_pool_size: int = 32,
        val_size: int = 8,
        test_size: int = 8,
        pool_seed: int = 0,
    ) -> None:
        self.image_size = image_size
        self.num_classes = num_classes
        self.train_pool_size = train_pool_size
        self.val_size = val_size
        self.test_size = test_size
        self.pool_seed = pool_seed

        self._train_images, self._train_labels = self._make_pool(
            train_pool_size,
            pool_seed * 1000 + 1,
        )
        self._val_images, self._val_labels = self._make_pool(
            val_size,
            pool_seed * 1000 + 2,
        )
        self._test_images, self._test_labels = self._make_pool(
            test_size,
            pool_seed * 1000 + 3,
        )

    def _make_pool(self, count: int, seed: int) -> tuple[torch.Tensor, NDArray[np.int64]]:
        generator = torch.Generator().manual_seed(seed)
        images = torch.randn(count, 3, self.image_size, self.image_size, generator=generator)
        labels = np.arange(count, dtype=np.int64) % self.num_classes
        return images, labels

    def load_splits(
        self,
        *,
        sample_size: int,
        seed: int,
        mode: RunMode,
    ) -> DatasetSplitBundle:
        if sample_size > self.train_pool_size:
            raise ValueError(
                f"sample_size={sample_size} exceeds train_pool_size={self.train_pool_size}"
            )
        selected = nested_stratified_indices(
            self._train_labels,
            sample_size=sample_size,
            seed=seed,
        )
        train_ds = TensorDataset(
            self._train_images[selected],
            torch.from_numpy(self._train_labels[selected]).long(),
        )
        val_ds = TensorDataset(
            self._val_images,
            torch.from_numpy(self._val_labels).long(),
        )
        test_ds = (
            None
            if mode == "pilot"
            else TensorDataset(
                self._test_images,
                torch.from_numpy(self._test_labels).long(),
            )
        )
        return DatasetSplitBundle(
            train=train_ds,
            val=val_ds,
            test=test_ds,
            num_classes=self.num_classes,
            image_size=self.image_size,
            train_indices=tuple(int(idx) for idx in selected),
            train_pool_size=self.train_pool_size,
        )
