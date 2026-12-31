"""Seam tests for PathMNIST, CIFAR-10, nested stratified splits, and data audits."""

from __future__ import annotations

import json
import pickle
from collections.abc import Sized
from pathlib import Path

import numpy as np
import pytest
import torch
from numpy.typing import NDArray

from looped_convnext import (
    CIFAR10Adapter,
    DatasetSplitBundle,
    LocalArtifactStore,
    PathMNISTAdapter,
    RunConfig,
    RunMode,
    SyntheticDatasetAdapter,
    audit_dataset,
    run_experiment,
)
from looped_convnext.adapters.datasets import CIFAR10_MEAN, CIFAR10_STD
from looped_convnext.adapters.stratified import (
    nested_stratified_indices,
    stratified_train_val_split,
)
from looped_convnext.cli import main as cli_main


def test_nested_stratified_indices_preserve_strict_inclusion_and_quotas() -> None:
    counts = [55, 5, 5, 5, 5, 5, 5, 5, 5, 5]
    labels = np.concatenate(
        [np.full(count, cls, dtype=np.int64) for cls, count in enumerate(counts)]
    )
    sizes = (10, 25, 50, 100)

    previous = np.array([], dtype=np.int64)
    for size in sizes:
        selected = nested_stratified_indices(labels, sample_size=size, seed=0)
        assert selected.shape == (size,)
        assert len(set(selected.tolist())) == size
        if len(previous) > 0:
            assert np.array_equal(selected[: len(previous)], previous)
            assert set(previous.tolist()) < set(selected.tolist())
        for cls, total_count in enumerate(counts):
            cls_count = int(np.sum(labels[selected] == cls))
            expected = size * total_count / len(labels)
            assert abs(cls_count - expected) < 1.0 + 1e-9
        previous = selected

    repeated = nested_stratified_indices(labels, sample_size=25, seed=0)
    exact_prefix = nested_stratified_indices(labels, sample_size=50, seed=0)[:25]
    assert np.array_equal(repeated, exact_prefix)

    other_seed = nested_stratified_indices(labels, sample_size=25, seed=1)
    assert set(other_seed.tolist()) != set(repeated.tolist())


def test_nested_stratified_indices_pathmnist_like_imbalance() -> None:
    counts = [470, 475, 518, 520, 400, 609, 394, 470, 644]
    labels = np.concatenate(
        [np.full(count, cls, dtype=np.int64) for cls, count in enumerate(counts)]
    )
    total = len(labels)
    assert total == 4500

    idx_small = nested_stratified_indices(labels, sample_size=45, seed=42)
    idx_mid = nested_stratified_indices(labels, sample_size=225, seed=42)
    idx_large = nested_stratified_indices(labels, sample_size=900, seed=42)
    idx_full = nested_stratified_indices(labels, sample_size=4500, seed=42)

    assert set(idx_small.tolist()) < set(idx_mid.tolist())
    assert set(idx_mid.tolist()) < set(idx_large.tolist())
    assert set(idx_large.tolist()) < set(idx_full.tolist())

    for size, subset in ((45, idx_small), (225, idx_mid), (900, idx_large)):
        for cls, total_count in enumerate(counts):
            cls_count = int(np.sum(labels[subset] == cls))
            assert abs(cls_count - size * total_count / total) < 1.0 + 1e-9


def test_stratified_train_val_split_is_disjoint_and_balanced() -> None:
    labels = np.repeat(np.arange(10, dtype=np.int64), 12)
    train_idx, val_idx = stratified_train_val_split(labels, val_size=20, seed=0)

    assert train_idx.shape == (100,)
    assert val_idx.shape == (20,)
    assert set(train_idx.tolist()).isdisjoint(set(val_idx.tolist()))
    assert set(train_idx.tolist()) | set(val_idx.tolist()) == set(range(120))
    for cls in range(10):
        assert int(np.sum(labels[val_idx] == cls)) == 2
        assert int(np.sum(labels[train_idx] == cls)) == 10

    with pytest.raises(ValueError, match="sample_size"):
        nested_stratified_indices(labels, sample_size=0, seed=0)
    with pytest.raises(ValueError, match="val_size"):
        stratified_train_val_split(labels, val_size=120, seed=0)


def _unique_uint8_images(count: int, size: int, offset: int) -> NDArray[np.uint8]:
    rng = np.random.default_rng(offset)
    images = rng.integers(0, 256, size=(count, size, size, 3), dtype=np.uint8)
    for idx in range(count):
        tag = offset * 1000 + idx
        images[idx, 0, 0, 0] = tag & 0xFF
        images[idx, 0, 0, 1] = (tag >> 8) & 0xFF
        images[idx, 0, 0, 2] = (tag >> 16) & 0xFF
    return images


def _write_pathmnist_fixture(
    root: Path,
    *,
    train_count: int = 36,
    val_count: int = 18,
    test_count: int = 18,
    duplicate_train_into_test: bool = False,
) -> tuple[NDArray[np.uint8], NDArray[np.uint8], NDArray[np.uint8]]:
    root.mkdir(parents=True, exist_ok=True)
    train_images = _unique_uint8_images(train_count, 64, offset=1)
    val_images = _unique_uint8_images(val_count, 64, offset=2)
    test_images = _unique_uint8_images(test_count, 64, offset=3)
    if duplicate_train_into_test:
        test_images[0] = train_images[0].copy()

    train_labels = np.arange(train_count, dtype=np.uint8).reshape(-1, 1) % 9
    val_labels = np.arange(val_count, dtype=np.uint8).reshape(-1, 1) % 9
    test_labels = np.arange(test_count, dtype=np.uint8).reshape(-1, 1) % 9
    np.savez(
        root / "pathmnist_64.npz",
        train_images=train_images,
        train_labels=train_labels,
        val_images=val_images,
        val_labels=val_labels,
        test_images=test_images,
        test_labels=test_labels,
    )
    return train_images, val_images, test_images


def _write_cifar10_fixture(
    root: Path,
    *,
    trainval_count: int = 120,
    test_count: int = 20,
    duplicate_train_into_val: bool = False,
    custom_trainval_images: NDArray[np.uint8] | None = None,
) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
    batch_dir = root / "cifar-10-batches-py"
    batch_dir.mkdir(parents=True, exist_ok=True)
    trainval = (
        custom_trainval_images.copy()
        if custom_trainval_images is not None
        else _unique_uint8_images(trainval_count, 32, offset=10)
    )
    if duplicate_train_into_val:
        trainval[1] = trainval[0].copy()
    test = _unique_uint8_images(test_count, 32, offset=20)
    trainval_labels = (np.arange(trainval_count, dtype=np.int64) % 10).tolist()
    test_labels = (np.arange(test_count, dtype=np.int64) % 10).tolist()

    per_batch = trainval_count // 5
    for batch_idx in range(5):
        start = batch_idx * per_batch
        end = trainval_count if batch_idx == 4 else (batch_idx + 1) * per_batch
        nhwc = trainval[start:end]
        flat = nhwc.transpose(0, 3, 1, 2).reshape(end - start, -1)
        payload = {b"data": flat, b"labels": trainval_labels[start:end]}
        with (batch_dir / f"data_batch_{batch_idx + 1}").open("wb") as handle:
            pickle.dump(payload, handle)

    test_flat = test.transpose(0, 3, 1, 2).reshape(test_count, -1)
    with (batch_dir / "test_batch").open("wb") as handle:
        pickle.dump({b"data": test_flat, b"labels": test_labels}, handle)
    return trainval, test


def _dihedral_variants(image: torch.Tensor) -> list[torch.Tensor]:
    variants: list[torch.Tensor] = []
    for k in range(4):
        rot = torch.rot90(image, k=k, dims=(1, 2))
        variants.append(rot)
        variants.append(torch.flip(rot, dims=(2,)))
    return variants


def test_pathmnist_adapter_loads_fixture_normalizes_and_applies_dihedral_aug(
    tmp_path: Path,
) -> None:
    missing = tmp_path / "missing_pm"
    with pytest.raises(FileNotFoundError, match="pathmnist_64.npz"):
        PathMNISTAdapter(missing, download=False).load_splits(
            sample_size=9, seed=0, mode="sweep"
        )

    pm_dir = tmp_path / "pm"
    train_raw, val_raw, test_raw = _write_pathmnist_fixture(pm_dir)
    adapter = PathMNISTAdapter(pm_dir, download=False)
    assert adapter.num_classes == 9
    assert adapter.image_size == 64
    assert adapter.train_pool_size == 36

    pilot = adapter.load_splits(sample_size=18, seed=0, mode="pilot")
    assert pilot.test is None
    assert pilot.num_classes == 9
    assert pilot.image_size == 64
    assert pilot.train_indices is not None
    assert len(pilot.train_indices) == 18

    sweep = adapter.load_splits(sample_size=18, seed=0, mode="sweep")
    assert sweep.test is not None
    assert sweep.train_indices == pilot.train_indices

    expected_val0 = (torch.from_numpy(val_raw[0]).permute(2, 0, 1).float() / 255.0 - 0.5) / 0.5
    val_img_a, val_lbl_a = sweep.val[0]
    val_img_b, val_lbl_b = sweep.val[0]
    assert torch.equal(val_img_a, expected_val0)
    assert torch.equal(val_img_b, expected_val0)
    assert val_lbl_a == 0 and val_lbl_b == 0

    expected_test0 = (torch.from_numpy(test_raw[0]).permute(2, 0, 1).float() / 255.0 - 0.5) / 0.5
    test_img, test_lbl = sweep.test[0]
    assert torch.equal(test_img, expected_test0)
    assert test_lbl == 0

    orig_idx = sweep.train_indices[0]
    base = (torch.from_numpy(train_raw[orig_idx]).permute(2, 0, 1).float() / 255.0 - 0.5) / 0.5
    allowed = _dihedral_variants(base)
    seen_indices: set[int] = set()
    for _ in range(64):
        aug_img, _ = sweep.train[0]
        matches = [i for i, ref in enumerate(allowed) if torch.equal(aug_img, ref)]
        assert len(matches) == 1
        seen_indices.add(matches[0])
    assert len(seen_indices) >= 6


def test_pathmnist_two_step_run_completes_through_runner_seam(tmp_path: Path) -> None:
    pm_dir = tmp_path / "pm"
    _write_pathmnist_fixture(pm_dir)
    adapter = PathMNISTAdapter(pm_dir, download=False)
    config = RunConfig(
        dataset="pathmnist",
        arm="Distinct",
        sample_size=18,
        seed=0,
        steps=2,
        batch_size=9,
        image_size=64,
        num_classes=9,
        mode="sweep",
        device="cpu",
    )
    result = run_experiment(config, adapter, LocalArtifactStore(root=tmp_path / "out"))
    assert result.param_count == 3_668_297
    assert result.flops_per_image == 1_971_982_848
    assert result.test_acc is not None


def test_cifar10_adapter_loads_fixture_pilots_safely_and_forbids_vertical_or_90deg(
    tmp_path: Path,
) -> None:
    missing = tmp_path / "missing_c10"
    with pytest.raises(FileNotFoundError, match="cifar-10-batches-py"):
        CIFAR10Adapter(missing, download=False, val_size=20).load_splits(
            sample_size=20, seed=0, mode="sweep"
        )

    # Top half red (240, 20, 20) and bottom half blue (20, 20, 240), with a left-right marker.
    asymmetric = np.zeros((120, 32, 32, 3), dtype=np.uint8)
    asymmetric[:, :16, :, 0] = 240
    asymmetric[:, :16, :, 1] = 20
    asymmetric[:, :16, :, 2] = 20
    asymmetric[:, 16:, :, 0] = 20
    asymmetric[:, 16:, :, 1] = 20
    asymmetric[:, 16:, :, 2] = 240
    asymmetric[:, :, :16, 1] = 180
    for idx in range(120):
        asymmetric[idx, 8, 8, 2] = idx

    c10_dir = tmp_path / "c10"
    trainval_raw, test_raw = _write_cifar10_fixture(
        c10_dir, custom_trainval_images=asymmetric
    )
    # Remove test_batch to prove pilot mode never reads it.
    (c10_dir / "cifar-10-batches-py" / "test_batch").unlink()
    adapter = CIFAR10Adapter(c10_dir, download=False, val_size=20, val_split_seed=0)
    assert adapter.num_classes == 10
    assert adapter.image_size == 32
    assert adapter.train_pool_size == 100

    pilot = adapter.load_splits(sample_size=20, seed=0, mode="pilot")
    assert pilot.test is None
    assert isinstance(pilot.val, Sized) and len(pilot.val) == 20
    assert pilot.train_indices is not None and len(pilot.train_indices) == 20

    # Restore test_batch for sweep verification.
    _write_cifar10_fixture(c10_dir, custom_trainval_images=asymmetric)
    sweep_adapter = CIFAR10Adapter(c10_dir, download=False, val_size=20, val_split_seed=0)
    sweep = sweep_adapter.load_splits(sample_size=20, seed=0, mode="sweep")
    assert sweep.test is not None

    mean_t = torch.tensor(CIFAR10_MEAN, dtype=torch.float32).view(3, 1, 1)
    std_t = torch.tensor(CIFAR10_STD, dtype=torch.float32).view(3, 1, 1)
    expected_test0 = (
        torch.from_numpy(test_raw[0]).permute(2, 0, 1).float() / 255.0 - mean_t
    ) / std_t
    test_img, test_lbl = sweep.test[0]
    assert torch.allclose(test_img, expected_test0, atol=1e-6)
    assert test_lbl == 0

    saw_hflip = False
    saw_crop_shift = False
    saw_identity = False
    for _ in range(48):
        aug_img, _ = sweep.train[0]
        denorm = aug_img * std_t + mean_t
        red_top = float(denorm[0, :10, :].mean().item())
        red_bot = float(denorm[0, 22:, :].mean().item())
        blue_top = float(denorm[2, :10, :].mean().item())
        blue_bot = float(denorm[2, 22:, :].mean().item())
        assert red_top > 0.7 and blue_bot > 0.7
        assert red_bot < 0.3 and blue_top < 0.3
        green_left = float(denorm[1, :, :12].mean().item())
        green_right = float(denorm[1, :, 20:].mean().item())
        if green_right > green_left + 0.2:
            saw_hflip = True
        elif green_left > green_right + 0.2:
            saw_identity = True
        boundary = denorm[0, 12:20, :].mean(dim=1)
        if not torch.allclose(boundary[:4], boundary[:1].expand(4), atol=0.05):
            saw_crop_shift = True
    assert saw_hflip and saw_identity and saw_crop_shift
    assert trainval_raw.shape == (120, 32, 32, 3)


def test_cifar10_two_step_run_completes_through_runner_seam(tmp_path: Path) -> None:
    c10_dir = tmp_path / "c10"
    _write_cifar10_fixture(c10_dir)
    adapter = CIFAR10Adapter(c10_dir, download=False, val_size=20, val_split_seed=0)
    config = RunConfig(
        dataset="cifar10",
        arm="Distinct",
        sample_size=20,
        seed=0,
        steps=2,
        batch_size=10,
        image_size=32,
        num_classes=10,
        mode="sweep",
        device="cpu",
    )
    result = run_experiment(config, adapter, LocalArtifactStore(root=tmp_path / "out"))
    assert result.param_count == 3_668_554
    assert result.flops_per_image == 492_999_680
    assert result.test_acc is not None


def test_audit_dataset_passes_on_synthetic_pathmnist_and_cifar10(tmp_path: Path) -> None:
    synthetic = SyntheticDatasetAdapter(
        image_size=32,
        num_classes=4,
        train_pool_size=40,
        val_size=8,
        test_size=8,
    )
    syn_report = audit_dataset(
        synthetic,
        sample_sizes=(8, 20, 40),
        seeds=(0, 1),
        dataset_name="synthetic",
    )
    assert syn_report.passed is True
    assert all(check.passed for check in syn_report.checks)
    encoded = json.dumps(syn_report.to_dict(), allow_nan=False)
    assert "pilot_test_lockout" in encoded

    pm_dir = tmp_path / "pm"
    _write_pathmnist_fixture(pm_dir)
    pm_report = audit_dataset(
        PathMNISTAdapter(pm_dir, download=False),
        sample_sizes=(9, 18, 36),
        seeds=(0, 1),
        dataset_name="pathmnist",
    )
    assert pm_report.passed is True
    assert all(check.passed for check in pm_report.checks)

    c10_dir = tmp_path / "c10"
    _write_cifar10_fixture(c10_dir)
    c10_report = audit_dataset(
        CIFAR10Adapter(c10_dir, download=False, val_size=20, val_split_seed=0),
        sample_sizes=(20, 50, 100),
        seeds=(0, 1),
        dataset_name="cifar10",
    )
    assert c10_report.passed is True
    assert all(check.passed for check in c10_report.checks)


def test_audit_dataset_detects_leakage_in_pathmnist_fixture(tmp_path: Path) -> None:
    pm_dir = tmp_path / "pm_leaky"
    _write_pathmnist_fixture(pm_dir, duplicate_train_into_test=True)
    report = audit_dataset(
        PathMNISTAdapter(pm_dir, download=False),
        sample_sizes=(9, 18, 36),
        seeds=(0, 1),
        dataset_name="pathmnist",
    )
    checks = {check.name: check for check in report.checks}
    assert report.passed is False
    assert checks["split_disjointness"].passed is False


class _BuggyAdapter:
    def __init__(
        self,
        *,
        leak_pilot_test: bool = False,
        non_nested: bool = False,
        single_class_only: bool = False,
        ignore_seed: bool = False,
    ) -> None:
        self._leak_pilot_test = leak_pilot_test
        self._non_nested = non_nested
        self._single_class_only = single_class_only
        self._ignore_seed = ignore_seed
        self.train_pool_size = 20
        self._images = torch.randn(20, 3, 16, 16, generator=torch.Generator().manual_seed(1))
        self._labels = torch.arange(20, dtype=torch.long) % 4
        self._val_images = torch.randn(8, 3, 16, 16, generator=torch.Generator().manual_seed(2))
        self._val_labels = torch.arange(8, dtype=torch.long) % 4
        self._test_images = torch.randn(8, 3, 16, 16, generator=torch.Generator().manual_seed(3))
        self._test_labels = torch.arange(8, dtype=torch.long) % 4

    def load_splits(
        self,
        *,
        sample_size: int,
        seed: int,
        mode: RunMode,
    ) -> DatasetSplitBundle:
        if self._single_class_only and sample_size < 20:
            indices = [i for i in range(20) if int(self._labels[i].item()) == 0][:sample_size]
        elif self._non_nested and sample_size == 8:
            indices = list(range(8))
        elif self._non_nested and sample_size == 12:
            indices = list(range(8, 20))
        elif self._ignore_seed:
            indices = list(range(sample_size))
        else:
            sel = nested_stratified_indices(
                self._labels.numpy().astype(np.int64),
                sample_size=sample_size,
                seed=seed,
            )
            indices = [int(i) for i in sel]
        test_ds = (
            torch.utils.data.TensorDataset(self._test_images, self._test_labels)
            if (mode == "sweep" or self._leak_pilot_test)
            else None
        )
        return DatasetSplitBundle(
            train=torch.utils.data.TensorDataset(self._images[indices], self._labels[indices]),
            val=torch.utils.data.TensorDataset(self._val_images, self._val_labels),
            test=test_ds,
            num_classes=4,
            image_size=16,
            train_indices=tuple(indices),
        )


def test_audit_dataset_flags_pilot_leak_nesting_balance_and_seed_failures() -> None:
    pilot_leak = audit_dataset(
        _BuggyAdapter(leak_pilot_test=True),
        sample_sizes=(8, 12, 20),
        seeds=(0, 1),
    )
    assert {c.name: c.passed for c in pilot_leak.checks}["pilot_test_lockout"] is False

    non_nested = audit_dataset(
        _BuggyAdapter(non_nested=True),
        sample_sizes=(8, 12, 20),
        seeds=(0, 1),
    )
    assert {c.name: c.passed for c in non_nested.checks}["nested_inclusion"] is False

    imbalanced = audit_dataset(
        _BuggyAdapter(single_class_only=True),
        sample_sizes=(4, 20),
        seeds=(0, 1),
    )
    assert {c.name: c.passed for c in imbalanced.checks}["class_balance"] is False

    same_seed = audit_dataset(
        _BuggyAdapter(ignore_seed=True),
        sample_sizes=(8, 12, 20),
        seeds=(0, 1),
    )
    assert {c.name: c.passed for c in same_seed.checks}["cross_seed_pairing"] is False


def test_cli_runs_pathmnist_and_cifar10_fixtures(tmp_path: Path) -> None:
    pm_dir = tmp_path / "pm"
    _write_pathmnist_fixture(pm_dir)
    exit_pm = cli_main(
        [
            "--dataset",
            "pathmnist",
            "--data-dir",
            str(pm_dir),
            "--arm",
            "Short",
            "--sample-size",
            "18",
            "--seed",
            "0",
            "--steps",
            "1",
            "--batch-size",
            "9",
            "--image-size",
            "64",
            "--num-classes",
            "9",
            "--mode",
            "pilot",
            "--output-dir",
            str(tmp_path / "out_pm"),
        ]
    )
    assert exit_pm == 0
    pm_metrics = LocalArtifactStore(root=tmp_path / "out_pm").load_metrics(
        "pathmnist__Short__n18__s0"
    )
    assert pm_metrics["param_count"] == 963_657
    assert pm_metrics["test_acc"] is None

    c10_dir = tmp_path / "c10"
    _write_cifar10_fixture(c10_dir)
    exit_c10 = cli_main(
        [
            "--dataset",
            "cifar10",
            "--data-dir",
            str(c10_dir),
            "--val-size",
            "20",
            "--arm",
            "Short",
            "--sample-size",
            "20",
            "--seed",
            "0",
            "--steps",
            "1",
            "--batch-size",
            "10",
            "--image-size",
            "32",
            "--num-classes",
            "10",
            "--mode",
            "sweep",
            "--output-dir",
            str(tmp_path / "out_c10"),
        ]
    )
    assert exit_c10 == 0
    c10_metrics = LocalArtifactStore(root=tmp_path / "out_c10").load_metrics(
        "cifar10__Short__n20__s0"
    )
    assert c10_metrics["param_count"] == 963_914
    assert c10_metrics["test_acc"] is not None

    with pytest.raises(SystemExit):
        cli_main(
            [
                "--dataset",
                "pathmnist",
                "--sample-size",
                "18",
                "--output-dir",
                str(tmp_path / "out_err"),
            ]
        )
