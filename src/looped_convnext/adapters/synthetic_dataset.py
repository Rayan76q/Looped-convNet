"""In-memory synthetic dataset adapter for fast CPU seam tests."""

from __future__ import annotations

import torch
from torch.utils.data import TensorDataset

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
    ) -> None:
        self.image_size = image_size
        self.num_classes = num_classes
        self.train_pool_size = train_pool_size
        self.val_size = val_size
        self.test_size = test_size

    def _make_split(self, count: int, seed: int) -> TensorDataset:
        generator = torch.Generator().manual_seed(seed)
        images = torch.randn(count, 3, self.image_size, self.image_size, generator=generator)
        labels = torch.randint(0, self.num_classes, (count,), generator=generator, dtype=torch.long)
        return TensorDataset(images, labels)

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
        train_ds = self._make_split(sample_size, seed * 1000 + 1)
        val_ds = self._make_split(self.val_size, seed * 1000 + 2)
        test_ds = None if mode == "pilot" else self._make_split(self.test_size, seed * 1000 + 3)
        return DatasetSplitBundle(
            train=train_ds,
            val=val_ds,
            test=test_ds,
            num_classes=self.num_classes,
            image_size=self.image_size,
        )
