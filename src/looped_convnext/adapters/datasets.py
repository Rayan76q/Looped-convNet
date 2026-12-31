"""Real-image dataset adapters for PathMNIST 64x64 and CIFAR-10."""

from __future__ import annotations

import hashlib
import pickle
import tarfile
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Final

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from torch.utils.data import Dataset

from looped_convnext.adapters._atomic import atomic_write
from looped_convnext.adapters.stratified import (
    nested_stratified_indices,
    stratified_train_val_split,
)
from looped_convnext.types import VALID_RUN_MODES, DatasetSplitBundle, RunMode

PATHMNIST_IMAGE_SIZE: Final[int] = 64
PATHMNIST_NUM_CLASSES: Final[int] = 9
PATHMNIST_MEAN: Final[tuple[float, float, float]] = (0.5, 0.5, 0.5)
PATHMNIST_STD: Final[tuple[float, float, float]] = (0.5, 0.5, 0.5)
PATHMNIST_URL: Final[str] = "https://zenodo.org/records/10519652/files/pathmnist_64.npz?download=1"

CIFAR10_IMAGE_SIZE: Final[int] = 32
CIFAR10_NUM_CLASSES: Final[int] = 10
CIFAR10_DEFAULT_VAL_SIZE: Final[int] = 5000
CIFAR10_MEAN: Final[tuple[float, float, float]] = (0.4914, 0.4822, 0.4465)
CIFAR10_STD: Final[tuple[float, float, float]] = (0.2470, 0.2435, 0.2616)
CIFAR10_URL: Final[str] = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"

_DOWNLOAD_TIMEOUT_SECONDS: Final[float] = 60.0

ImageTransform = Callable[[torch.Tensor, torch.Generator], torch.Tensor]


@dataclass
class _SplitArrays:
    images: NDArray[np.uint8]
    labels: NDArray[np.int64]
    source_ids: tuple[str, ...]
    _fingerprints: tuple[bytes, ...] | None = field(default=None, init=False, repr=False)

    def fingerprints(self) -> tuple[bytes, ...]:
        if self._fingerprints is None:
            self._fingerprints = tuple(
                hashlib.blake2b(self.images[idx].tobytes(), digest_size=16).digest()
                for idx in range(int(self.images.shape[0]))
            )
        return self._fingerprints


def pathmnist_train_transform(image: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Apply dihedral D4 augmentation (90-degree rotations and H/V flips)."""
    k = int(torch.randint(0, 4, (1,), generator=generator).item())
    if k > 0:
        image = torch.rot90(image, k=k, dims=(1, 2))
    if bool(torch.rand(1, generator=generator).item() < 0.5):
        image = torch.flip(image, dims=(2,))
    if bool(torch.rand(1, generator=generator).item() < 0.5):
        image = torch.flip(image, dims=(1,))
    return image


def cifar10_train_transform(image: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Apply horizontal flip and 4-pixel reflect-padded random crop."""
    if bool(torch.rand(1, generator=generator).item() < 0.5):
        image = torch.flip(image, dims=(2,))
    _, height, width = image.shape
    padding = 4
    padded = F.pad(image.unsqueeze(0), (padding, padding, padding, padding), mode="reflect")
    padded = padded.squeeze(0)
    top = int(torch.randint(0, 2 * padding + 1, (1,), generator=generator).item())
    left = int(torch.randint(0, 2 * padding + 1, (1,), generator=generator).item())
    return padded[:, top : top + height, left : left + width]


def _download_atomic(url: str, destination: Path) -> None:
    def _stream(handle: BinaryIO) -> None:
        with urllib.request.urlopen(url, timeout=_DOWNLOAD_TIMEOUT_SECONDS) as response:
            while True:
                chunk = response.read(1 << 20)
                if not chunk:
                    break
                handle.write(chunk)

    atomic_write(destination, _stream)


def _safe_extract_tar_gz(archive_path: Path, destination: Path) -> None:
    root = destination.resolve()
    with tarfile.open(archive_path, "r:gz") as archive:
        members = archive.getmembers()
        for member in members:
            if member.issym() or member.islnk():
                raise ValueError(f"Refusing link entry in archive: {member.name!r}")
            member_path = Path(member.name)
            if member_path.is_absolute():
                raise ValueError(f"Refusing absolute path in archive: {member.name!r}")
            resolved = (root / member_path).resolve()
            if not resolved.is_relative_to(root):
                raise ValueError(f"Refusing path traversal in archive: {member.name!r}")
        for member in members:
            archive.extract(member, path=root)


def _validate_images_and_labels(
    images: Any,
    labels: Any,
    *,
    expected_size: int,
    num_classes: int,
    split_name: str,
) -> tuple[NDArray[np.uint8], NDArray[np.int64]]:
    img_arr = np.asarray(images)
    if img_arr.dtype != np.uint8:
        raise ValueError(f"{split_name} images must have dtype uint8, got {img_arr.dtype}")
    if img_arr.ndim != 4 or img_arr.shape[1:] != (expected_size, expected_size, 3):
        raise ValueError(
            f"{split_name} images must have shape (N, {expected_size}, {expected_size}, 3), "
            f"got {img_arr.shape}"
        )
    lbl_arr = np.asarray(labels).reshape(-1)
    if lbl_arr.size != img_arr.shape[0]:
        raise ValueError(
            f"{split_name} label count ({lbl_arr.size}) does not match images ({img_arr.shape[0]})"
        )
    lbl_int = lbl_arr.astype(np.int64)
    if not np.array_equal(lbl_arr, lbl_int):
        raise ValueError(f"{split_name} labels must be integer values")
    if lbl_int.size > 0:
        min_label = int(np.min(lbl_int))
        max_label = int(np.max(lbl_int))
        if min_label < 0 or max_label >= num_classes:
            raise ValueError(
                f"{split_name} labels must lie in [0, {num_classes - 1}], "
                f"got [{min_label}, {max_label}]"
            )
    return img_arr, lbl_int


class ImageSplitDataset(Dataset[tuple[torch.Tensor, int]]):
    """Zero-copy view over a cached NHWC uint8 image pool with optional train transform."""

    def __init__(
        self,
        split: _SplitArrays,
        *,
        indices: NDArray[np.int64] | None = None,
        mean: tuple[float, float, float],
        std: tuple[float, float, float],
        transform: ImageTransform | None = None,
        generator: torch.Generator | None = None,
    ) -> None:
        self._split = split
        self._indices = indices
        self._mean = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
        self._std = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)
        self._transform = transform
        self._generator = generator if generator is not None else torch.Generator()

    def __len__(self) -> int:
        if self._indices is not None:
            return int(self._indices.size)
        return int(self._split.labels.size)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        pool_idx = int(self._indices[index]) if self._indices is not None else index
        tensor = torch.from_numpy(self._split.images[pool_idx].copy()).permute(2, 0, 1).float()
        tensor = tensor / 255.0
        if self._transform is not None:
            tensor = self._transform(tensor, self._generator)
        normalized = (tensor - self._mean) / self._std
        return normalized, int(self._split.labels[pool_idx])

    def labels_array(self) -> NDArray[np.int64]:
        """Return a copy of the split labels for data auditing."""
        if self._indices is not None:
            return self._split.labels[self._indices].copy()
        return self._split.labels.copy()

    def source_ids_tuple(self) -> tuple[str, ...]:
        """Return ordered source identifiers for disjointness auditing."""
        if self._indices is not None:
            return tuple(self._split.source_ids[int(idx)] for idx in self._indices)
        return self._split.source_ids

    def ordered_fingerprints(self) -> tuple[bytes, ...]:
        """Return ordered blake2b digests of unaugmented raw image bytes."""
        pool_fps = self._split.fingerprints()
        if self._indices is not None:
            return tuple(pool_fps[int(idx)] for idx in self._indices)
        return pool_fps


class RealImageDatasetAdapter:
    """Base adapter providing nested stratified Sample Size splits and lazy test loading."""

    _image_size: int
    _num_classes: int
    _mean: tuple[float, float, float]
    _std: tuple[float, float, float]
    _train_transform: ImageTransform

    def __init__(self, root: Path | str, *, download: bool = False) -> None:
        self.root = Path(root)
        self.download = download
        self._train_split: _SplitArrays | None = None
        self._val_split: _SplitArrays | None = None
        self._test_split: _SplitArrays | None = None

    @property
    def image_size(self) -> int:
        """Square input image height and width."""
        return self._image_size

    @property
    def num_classes(self) -> int:
        """Number of target classes."""
        return self._num_classes

    @property
    def train_pool_size(self) -> int:
        """Total number of available training images before Sample Size subsetting."""
        train_split, _ = self._ensure_train_val()
        return int(train_split.labels.size)

    def _load_train_val(self) -> tuple[_SplitArrays, _SplitArrays]:
        raise NotImplementedError

    def _load_test(self) -> _SplitArrays:
        raise NotImplementedError

    def _ensure_train_val(self) -> tuple[_SplitArrays, _SplitArrays]:
        if self._train_split is None or self._val_split is None:
            self._train_split, self._val_split = self._load_train_val()
        return self._train_split, self._val_split

    def _ensure_test(self) -> _SplitArrays:
        if self._test_split is None:
            self._test_split = self._load_test()
        return self._test_split

    def load_splits(
        self,
        *,
        sample_size: int,
        seed: int,
        mode: RunMode,
    ) -> DatasetSplitBundle:
        """Load nested stratified train split, clean val split, and Sweep-only test split."""
        if mode not in VALID_RUN_MODES:
            raise ValueError(f"mode must be 'pilot' or 'sweep', got {mode!r}")
        train_pool, val_pool = self._ensure_train_val()
        selected = nested_stratified_indices(
            train_pool.labels,
            sample_size=sample_size,
            seed=seed,
        )
        train_gen = torch.Generator().manual_seed(seed * 1009 + 17)
        train_ds = ImageSplitDataset(
            train_pool,
            indices=selected,
            mean=self._mean,
            std=self._std,
            transform=self._train_transform,
            generator=train_gen,
        )
        val_ds = ImageSplitDataset(
            val_pool,
            mean=self._mean,
            std=self._std,
            transform=None,
        )
        test_ds: ImageSplitDataset | None = None
        if mode == "sweep":
            test_pool = self._ensure_test()
            test_ds = ImageSplitDataset(
                test_pool,
                mean=self._mean,
                std=self._std,
                transform=None,
            )
        return DatasetSplitBundle(
            train=train_ds,
            val=val_ds,
            test=test_ds,
            num_classes=self._num_classes,
            image_size=self._image_size,
            train_indices=tuple(int(idx) for idx in selected),
            train_pool_size=int(train_pool.labels.size),
        )


class PathMNISTAdapter(RealImageDatasetAdapter):
    """MedMNIST v2 PathMNIST 64x64 adapter with dihedral D4 training augmentation."""

    _image_size = PATHMNIST_IMAGE_SIZE
    _num_classes = PATHMNIST_NUM_CLASSES
    _mean = PATHMNIST_MEAN
    _std = PATHMNIST_STD
    _train_transform = staticmethod(pathmnist_train_transform)

    def _archive_path(self) -> Path:
        return self.root / "pathmnist_64.npz"

    def _ensure_archive(self) -> Path:
        path = self._archive_path()
        if not path.is_file():
            if not self.download:
                raise FileNotFoundError(
                    f"PathMNIST archive not found at {path}. "
                    "Pass download=True to fetch pathmnist_64.npz."
                )
            _download_atomic(PATHMNIST_URL, path)
        return path

    def _load_train_val(self) -> tuple[_SplitArrays, _SplitArrays]:
        path = self._ensure_archive()
        with np.load(path, allow_pickle=False) as data:
            train_imgs, train_lbls = _validate_images_and_labels(
                data["train_images"],
                data["train_labels"],
                expected_size=PATHMNIST_IMAGE_SIZE,
                num_classes=PATHMNIST_NUM_CLASSES,
                split_name="pathmnist train",
            )
            val_imgs, val_lbls = _validate_images_and_labels(
                data["val_images"],
                data["val_labels"],
                expected_size=PATHMNIST_IMAGE_SIZE,
                num_classes=PATHMNIST_NUM_CLASSES,
                split_name="pathmnist val",
            )
        train_ids = tuple(f"pathmnist:train:{i}" for i in range(int(train_lbls.size)))
        val_ids = tuple(f"pathmnist:val:{i}" for i in range(int(val_lbls.size)))
        return (
            _SplitArrays(train_imgs, train_lbls, train_ids),
            _SplitArrays(val_imgs, val_lbls, val_ids),
        )

    def _load_test(self) -> _SplitArrays:
        path = self._ensure_archive()
        with np.load(path, allow_pickle=False) as data:
            test_imgs, test_lbls = _validate_images_and_labels(
                data["test_images"],
                data["test_labels"],
                expected_size=PATHMNIST_IMAGE_SIZE,
                num_classes=PATHMNIST_NUM_CLASSES,
                split_name="pathmnist test",
            )
        test_ids = tuple(f"pathmnist:test:{i}" for i in range(int(test_lbls.size)))
        return _SplitArrays(test_imgs, test_lbls, test_ids)


class CIFAR10Adapter(RealImageDatasetAdapter):
    """CIFAR-10 adapter with stratified train/val split and H-flip plus crop augmentation."""

    _image_size = CIFAR10_IMAGE_SIZE
    _num_classes = CIFAR10_NUM_CLASSES
    _mean = CIFAR10_MEAN
    _std = CIFAR10_STD
    _train_transform = staticmethod(cifar10_train_transform)

    def __init__(
        self,
        root: Path | str,
        *,
        download: bool = False,
        val_size: int = CIFAR10_DEFAULT_VAL_SIZE,
        val_split_seed: int = 0,
    ) -> None:
        if val_size <= 0:
            raise ValueError(f"val_size must be positive, got {val_size}")
        super().__init__(root, download=download)
        self.val_size = val_size
        self.val_split_seed = val_split_seed

    def _batch_dir(self) -> Path:
        return self.root / "cifar-10-batches-py"

    def _ensure_batch_dir(self, *, include_test: bool = False) -> Path:
        batch_dir = self._batch_dir()
        required = [batch_dir / f"data_batch_{i}" for i in range(1, 6)]
        if include_test:
            required.append(batch_dir / "test_batch")
        if not all(path.is_file() for path in required):
            if not self.download:
                raise FileNotFoundError(
                    f"CIFAR-10 batches not found under {batch_dir}. "
                    "Pass download=True to fetch cifar-10-python.tar.gz."
                )
            archive_path = self.root / "cifar-10-python.tar.gz"
            _download_atomic(CIFAR10_URL, archive_path)
            _safe_extract_tar_gz(archive_path, self.root)
        return batch_dir

    @staticmethod
    def _read_batch(path: Path, split_name: str) -> tuple[NDArray[np.uint8], NDArray[np.int64]]:
        with path.open("rb") as handle:
            raw: dict[bytes, Any] = pickle.load(handle, encoding="bytes")
        flat = np.asarray(raw[b"data"])
        if flat.ndim != 2 or flat.shape[1] != 3 * CIFAR10_IMAGE_SIZE * CIFAR10_IMAGE_SIZE:
            raise ValueError(f"{split_name} data must have shape (N, 3072), got {flat.shape}")
        images = flat.reshape(-1, 3, CIFAR10_IMAGE_SIZE, CIFAR10_IMAGE_SIZE).transpose(0, 2, 3, 1)
        return _validate_images_and_labels(
            images,
            raw[b"labels"],
            expected_size=CIFAR10_IMAGE_SIZE,
            num_classes=CIFAR10_NUM_CLASSES,
            split_name=split_name,
        )

    def _load_train_val(self) -> tuple[_SplitArrays, _SplitArrays]:
        batch_dir = self._ensure_batch_dir(include_test=False)
        image_parts: list[NDArray[np.uint8]] = []
        label_parts: list[NDArray[np.int64]] = []
        for batch_index in range(1, 6):
            imgs, lbls = self._read_batch(
                batch_dir / f"data_batch_{batch_index}",
                f"cifar10 data_batch_{batch_index}",
            )
            image_parts.append(imgs)
            label_parts.append(lbls)
        all_images = np.concatenate(image_parts, axis=0)
        all_labels = np.concatenate(label_parts, axis=0)
        train_idx, val_idx = stratified_train_val_split(
            all_labels,
            val_size=self.val_size,
            seed=self.val_split_seed,
        )
        train_ids = tuple(f"cifar10:trainval:{int(idx)}" for idx in train_idx)
        val_ids = tuple(f"cifar10:trainval:{int(idx)}" for idx in val_idx)
        return (
            _SplitArrays(all_images[train_idx], all_labels[train_idx], train_ids),
            _SplitArrays(all_images[val_idx], all_labels[val_idx], val_ids),
        )

    def _load_test(self) -> _SplitArrays:
        batch_dir = self._ensure_batch_dir(include_test=True)
        test_path = batch_dir / "test_batch"
        if not test_path.is_file():
            raise FileNotFoundError(f"CIFAR-10 test_batch not found at {test_path}")
        test_imgs, test_lbls = self._read_batch(test_path, "cifar10 test_batch")
        test_ids = tuple(f"cifar10:test:{i}" for i in range(int(test_lbls.size)))
        return _SplitArrays(test_imgs, test_lbls, test_ids)
