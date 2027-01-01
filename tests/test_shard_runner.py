"""Seam tests for resumable Pilot and Sweep Shard orchestration."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest
import torch
from torch.utils.data import TensorDataset

import looped_convnext
from looped_convnext import (
    ColabJobSpec,
    DatasetSplitBundle,
    LocalArtifactStore,
    RunConfig,
    RunMode,
    RunResult,
    SyntheticDatasetAdapter,
    run_experiment,
)
from looped_convnext.colab_launcher import build_remote_runner_command
from looped_convnext.shard_cli import main as shard_cli_main
from looped_convnext.shard_runner import (
    PilotShardConfig,
    SweepShardConfig,
    run_pilot_shard,
    run_sweep_shard,
)


def _seed_pilot_metrics(
    store: LocalArtifactStore,
    cfg: RunConfig,
    *,
    ema_val_acc: float,
    ema_val_loss: float,
    wall_seconds: float,
    peak_vram_mb: float | None = None,
) -> None:
    result = RunResult(
        run_id=cfg.run_id,
        dataset=cfg.dataset,
        arm=cfg.arm,
        sample_size=cfg.sample_size,
        seed=cfg.seed,
        mode="pilot",
        steps_completed=cfg.steps,
        param_count=100,
        flops_per_image=200,
        resolved_precision="fp32",
        use_grad_scaler=False,
        final_train_loss=ema_val_loss,
        val_loss=ema_val_loss,
        val_acc=ema_val_acc,
        ema_val_loss=ema_val_loss,
        ema_val_acc=ema_val_acc,
        test_loss=None,
        test_acc=None,
        ema_test_loss=None,
        ema_test_acc=None,
        wall_seconds=wall_seconds,
        config=cfg.to_dict(),
        peak_vram_mb=peak_vram_mb,
    )
    store.save_metrics(result.run_id, result.to_dict())


def test_run_id_suffix_peak_vram_and_local_store_extensions(tmp_path: Path) -> None:
    base_cfg = RunConfig(
        dataset="synthetic",
        arm="Short",
        sample_size=8,
        seed=0,
        steps=1,
        batch_size=4,
        image_size=32,
        num_classes=9,
        run_id_suffix="",
    )
    assert base_cfg.run_id == "synthetic__Short__n8__s0"

    suffixed_cfg = RunConfig(
        dataset="synthetic",
        arm="Short",
        sample_size=8,
        seed=0,
        steps=1,
        batch_size=4,
        image_size=32,
        num_classes=9,
        run_id_suffix="pilot__lr0p001__rs1p0",
    )
    assert suffixed_cfg.run_id == "synthetic__Short__n8__s0__pilot__lr0p001__rs1p0"

    for bad_suffix in ("a/b", "../x", " bad ", r"a\b"):
        with pytest.raises(ValueError, match="run_id_suffix"):
            RunConfig(
                dataset="synthetic",
                arm="Short",
                sample_size=8,
                seed=0,
                steps=1,
                batch_size=4,
                image_size=32,
                num_classes=9,
                run_id_suffix=bad_suffix,
            )

    adapter = SyntheticDatasetAdapter(
        image_size=32,
        num_classes=9,
        train_pool_size=16,
        val_size=4,
        test_size=4,
    )
    store = LocalArtifactStore(root=tmp_path)

    result = run_experiment(base_cfg, adapter, store)
    assert result.peak_vram_mb is None
    assert RunResult.from_dict(store.load_metrics(result.run_id)) == result

    assert store.has_metrics("missing__run") is False

    store.metrics_dir.mkdir(parents=True, exist_ok=True)
    tmp_only_path = store.metrics_dir / ".tmp_only.partial.tmp"
    tmp_only_path.write_text('{"run_id": "tmp_only"}', encoding="utf-8")
    assert store.has_metrics("tmp_only") is False

    for bad_id, contents in (
        ("truncated", '{"run_id":'),
        ("list_json", "[1, 2]"),
        ("nan_json", '{"val_acc": NaN}'),
    ):
        store.metrics_path(bad_id).write_text(contents, encoding="utf-8")
        assert store.has_metrics(bad_id) is False

    assert store.has_metrics(result.run_id) is True

    assert store.has_checkpoint(result.run_id) is True
    store.delete_checkpoint(result.run_id)
    assert store.has_checkpoint(result.run_id) is False
    store.delete_checkpoint(result.run_id)
    assert store.has_metrics(result.run_id) is True
    assert RunResult.from_dict(store.load_metrics(result.run_id)) == result

    report_payload = {"go_decision": "go", "count": 2}
    store.save_report("pilot_report", report_payload)
    assert (tmp_path / "pilot_report.json").is_file()
    assert store.load_report("pilot_report") == report_payload

    with pytest.raises(ValueError, match="Out of range float values"):
        store.save_report("bad_report", {"value": float("nan")})
    assert not (tmp_path / "bad_report.json").exists()

    for bad_name in ("../bad", ".hidden", "sub/name"):
        with pytest.raises(ValueError, match="report name"):
            store.save_report(bad_name, {"ok": True})
        with pytest.raises(ValueError, match="report name"):
            store.load_report(bad_name)


class _LeakingTestAdapter:
    def __init__(self, inner: SyntheticDatasetAdapter) -> None:
        self._inner = inner

    def load_splits(
        self,
        *,
        sample_size: int,
        seed: int,
        mode: RunMode,
    ) -> DatasetSplitBundle:
        bundle = self._inner.load_splits(sample_size=sample_size, seed=seed, mode=mode)
        return DatasetSplitBundle(
            train=bundle.train,
            val=bundle.val,
            test=bundle.val,
            num_classes=bundle.num_classes,
            image_size=bundle.image_size,
            train_indices=bundle.train_indices,
            train_pool_size=bundle.train_pool_size,
        )


class _DivergingOnceAdapter:
    def __init__(self, inner: SyntheticDatasetAdapter) -> None:
        self._inner = inner
        self.calls = 0

    def load_splits(
        self,
        *,
        sample_size: int,
        seed: int,
        mode: RunMode,
    ) -> DatasetSplitBundle:
        self.calls += 1
        bundle = self._inner.load_splits(sample_size=sample_size, seed=seed, mode=mode)
        if self.calls == 1:
            bad_images = torch.full(
                (sample_size, 3, bundle.image_size, bundle.image_size),
                float("nan"),
            )
            bad_labels = torch.zeros(sample_size, dtype=torch.long)
            return DatasetSplitBundle(
                train=TensorDataset(bad_images, bad_labels),
                val=bundle.val,
                test=bundle.test,
                num_classes=bundle.num_classes,
                image_size=bundle.image_size,
                train_indices=bundle.train_indices,
                train_pool_size=bundle.train_pool_size,
            )
        return bundle


def test_pilot_report_exact_literals_and_default_thresholds(tmp_path: Path) -> None:
    store = LocalArtifactStore(root=tmp_path)
    config = PilotShardConfig(
        dataset="pathmnist",
        seeds=(0,),
        arms=("Short", "Looped"),
        sample_sizes=(450,),
        lrs=(5e-4, 1e-3),
        residual_scales=("1.0", "1/R"),
        steps=2,
        batch_size=4,
        device="cpu",
        resume=True,
    )
    assert config.projected_sweep_runs == 100
    assert config.min_val_acc == pytest.approx(1.0 / 9.0)
    assert config.report_name == "pilot_report__pathmnist__s0"

    seeded_specs: dict[str, tuple[float, float, float, float]] = {
        "pathmnist__Short__n450__s0__pilot__lr0p0005__rs1p0": (0.40, 1.20, 18.0, 1000.0),
        "pathmnist__Short__n450__s0__pilot__lr0p001__rs1p0": (0.55, 0.95, 36.0, 1200.0),
        "pathmnist__Looped__n450__s0__pilot__lr0p0005__rs1p0": (0.45, 1.10, 36.0, 1400.0),
        "pathmnist__Looped__n450__s0__pilot__lr0p001__rs1p0": (0.50, 1.00, 54.0, 1500.0),
        "pathmnist__Looped__n450__s0__pilot__lr0p0005__rs1overR": (0.70, 0.70, 36.0, 1600.0),
        "pathmnist__Looped__n450__s0__pilot__lr0p001__rs1overR": (0.60, 0.85, 36.0, 1300.0),
    }
    for run_cfg in config.expand_run_configs():
        acc, loss, wall_s, vram_mb = seeded_specs[run_cfg.run_id]
        _seed_pilot_metrics(
            store,
            run_cfg,
            ema_val_acc=acc,
            ema_val_loss=loss,
            wall_seconds=wall_s,
            peak_vram_mb=vram_mb,
        )

    adapter = SyntheticDatasetAdapter(
        image_size=64,
        num_classes=9,
        train_pool_size=16,
        val_size=4,
        test_size=4,
    )
    report = run_pilot_shard(config, adapter, store)

    assert report.total_runs == 6
    assert report.executed_runs == 0
    assert report.skipped_runs == 6
    assert report.diverged_runs == 0
    assert report.seconds_per_run_mean == pytest.approx(36.0)
    assert report.seconds_per_run_max == pytest.approx(54.0)
    assert report.peak_vram_mb_max == pytest.approx(1600.0)
    assert report.estimated_sweep_hours == pytest.approx(1.0)
    assert report.best_val_acc_per_arm == {"Short": 0.55, "Looped": 0.70}
    assert report.recommended_lr_per_arm == {"Short": 1e-3, "Looped": 5e-4}
    assert report.recommended_residual_scale == "1/R"
    assert report.go_decision == "go"
    assert report.no_go_reasons == ()

    saved = store.load_report("pilot_report__pathmnist__s0")
    assert saved["estimated_sweep_hours"] == pytest.approx(1.0)
    assert saved["recommended_residual_scale"] == "1/R"
    assert saved["recommended_lr_per_arm"] == {"Short": 1e-3, "Looped": 5e-4}

    c10_cfg = PilotShardConfig(
        dataset="cifar10",
        seeds=(0,),
        arms=("Short",),
        sample_sizes=(500,),
        lrs=(1e-3,),
        steps=2,
        batch_size=4,
    )
    assert c10_cfg.projected_sweep_runs == 50
    assert c10_cfg.min_val_acc == pytest.approx(0.1)
    assert c10_cfg.report_name == "pilot_report__cifar10__s0"
    c10_store = LocalArtifactStore(root=tmp_path / "c10")
    _seed_pilot_metrics(
        c10_store,
        c10_cfg.expand_run_configs()[0],
        ema_val_acc=0.05,
        ema_val_loss=2.5,
        wall_seconds=72.0,
    )
    c10_report = run_pilot_shard(c10_cfg, adapter, c10_store)
    assert c10_report.estimated_sweep_hours == pytest.approx(1.0)
    assert c10_report.go_decision == "no-go"
    assert any("min_val_acc" in reason for reason in c10_report.no_go_reasons)


def test_pilot_shard_survives_divergent_candidate_and_writes_report(tmp_path: Path) -> None:
    config = PilotShardConfig(
        dataset="synthetic",
        seeds=(0,),
        arms=("Looped",),
        sample_sizes=(8,),
        lrs=(1e-3,),
        residual_scales=("1.0", "1/R"),
        steps=1,
        batch_size=4,
        image_size=32,
        num_classes=9,
        device="cpu",
        min_val_acc=0.0,
        resume=True,
    )
    base_adapter = SyntheticDatasetAdapter(
        image_size=32,
        num_classes=9,
        train_pool_size=16,
        val_size=4,
        test_size=4,
    )
    diverging_adapter = _DivergingOnceAdapter(base_adapter)
    store = LocalArtifactStore(root=tmp_path)

    report = run_pilot_shard(config, diverging_adapter, store)

    assert report.total_runs == 2
    assert report.executed_runs == 2
    assert report.diverged_runs == 1
    assert report.candidates[0].diverged is True
    assert report.candidates[0].residual_scale == "1.0"
    assert report.candidates[0].error is not None
    assert report.candidates[1].diverged is False
    assert report.candidates[1].residual_scale == "1/R"
    assert report.recommended_residual_scale == "1/R"
    assert report.recommended_lr_per_arm == {"Looped": 1e-3}
    assert report.go_decision == "go"
    assert store.report_path("pilot_report__synthetic__s0").is_file()

    assert diverging_adapter.calls == 2
    resumed = run_pilot_shard(config, diverging_adapter, store)
    assert diverging_adapter.calls == 2
    assert resumed.skipped_runs == 2
    assert resumed.executed_runs == 0
    assert resumed.diverged_runs == 1


def test_pilot_shard_lockout_refuses_non_none_test_split_before_training(tmp_path: Path) -> None:
    config = PilotShardConfig(
        dataset="synthetic",
        seeds=(0,),
        arms=("Short",),
        sample_sizes=(8,),
        lrs=(1e-3,),
        residual_scales=("1.0",),
        steps=1,
        batch_size=4,
        image_size=32,
        num_classes=9,
        device="cpu",
    )
    leaking_adapter = _LeakingTestAdapter(
        SyntheticDatasetAdapter(
            image_size=32,
            num_classes=9,
            train_pool_size=16,
            val_size=4,
            test_size=4,
        )
    )
    store = LocalArtifactStore(root=tmp_path)

    with pytest.raises(ValueError, match="test split"):
        run_pilot_shard(config, leaking_adapter, store)

    assert not store.metrics_dir.exists() or list(store.metrics_dir.glob("*.json")) == []
    assert not store.checkpoints_dir.exists() or list(store.checkpoints_dir.glob("*.pt")) == []


def test_sweep_matrix_expansion_pathmnist_and_cifar10_disjoint_seed_shards() -> None:
    pm_a = SweepShardConfig(
        dataset="pathmnist",
        seeds=(2, 0, 1),
        lr_per_arm={"Looped": 2e-3},
    )
    pm_b = SweepShardConfig(dataset="pathmnist", seeds=(3, 4))

    assert pm_a.seeds == (0, 1, 2)
    assert pm_a.sample_sizes == (450, 2250, 9000, 89996)
    assert pm_a.image_size == 64
    assert pm_a.num_classes == 9
    assert pm_a.report_name == "shard_summary__pathmnist__s0-1-2"
    assert pm_b.report_name == "shard_summary__pathmnist__s3-4"

    pm_a_cfgs = pm_a.expand_run_configs()
    pm_b_cfgs = pm_b.expand_run_configs()
    assert len(pm_a_cfgs) == 60
    assert len(pm_b_cfgs) == 40

    pm_a_ids = {cfg.run_id for cfg in pm_a_cfgs}
    pm_b_ids = {cfg.run_id for cfg in pm_b_cfgs}
    assert pm_a_ids.isdisjoint(pm_b_ids)
    assert len(pm_a_ids | pm_b_ids) == 100
    assert "pathmnist__Distinct__n450__s0" in pm_a_ids
    assert "pathmnist__Looped-SpatialUntied__n89996__s4" in pm_b_ids

    for cfg in pm_a_cfgs:
        if cfg.arm == "Looped":
            assert cfg.lr == 2e-3
        else:
            assert cfg.lr == 1e-3

    c10_a = SweepShardConfig(dataset="cifar10", seeds=(0, 1, 2))
    c10_b = SweepShardConfig(dataset="cifar10", seeds=(3, 4))

    assert c10_a.sample_sizes == (500, 45000)
    assert c10_a.image_size == 32
    assert c10_a.num_classes == 10
    assert c10_a.report_name == "shard_summary__cifar10__s0-1-2"
    assert c10_b.report_name == "shard_summary__cifar10__s3-4"

    c10_a_cfgs = c10_a.expand_run_configs()
    c10_b_cfgs = c10_b.expand_run_configs()
    assert len(c10_a_cfgs) == 30
    assert len(c10_b_cfgs) == 20

    c10_a_ids = {cfg.run_id for cfg in c10_a_cfgs}
    c10_b_ids = {cfg.run_id for cfg in c10_b_cfgs}
    assert c10_a_ids.isdisjoint(c10_b_ids)
    assert len(c10_a_ids | c10_b_ids) == 50
    assert "cifar10__Looped__n500__s0" in c10_a_ids
    assert "cifar10__Narrow__n45000__s4" in c10_b_ids


def test_sweep_shard_executes_disjoint_seed_shards_without_report_collision(
    tmp_path: Path,
) -> None:
    adapter = SyntheticDatasetAdapter(
        image_size=32,
        num_classes=9,
        train_pool_size=16,
        val_size=4,
        test_size=4,
    )
    store = LocalArtifactStore(root=tmp_path)

    shard_1 = SweepShardConfig(
        dataset="synthetic",
        seeds=(0, 1),
        arms=("Short",),
        sample_sizes=(8,),
        steps=1,
        batch_size=4,
        image_size=32,
        num_classes=9,
        device="cpu",
    )
    summary_1 = run_sweep_shard(shard_1, adapter, store)
    assert summary_1.total_runs == 2
    assert summary_1.executed_runs == 2
    assert summary_1.skipped_runs == 0

    s0_path = store.metrics_path("synthetic__Short__n8__s0")
    s1_path = store.metrics_path("synthetic__Short__n8__s1")
    os.utime(s0_path, (1_700_000_000, 1_700_000_000))
    os.utime(s1_path, (1_700_000_000, 1_700_000_000))
    s0_bytes = s0_path.read_bytes()
    s1_bytes = s1_path.read_bytes()

    shard_2 = SweepShardConfig(
        dataset="synthetic",
        seeds=(2,),
        arms=("Short",),
        sample_sizes=(8,),
        steps=1,
        batch_size=4,
        image_size=32,
        num_classes=9,
        device="cpu",
    )
    summary_2 = run_sweep_shard(shard_2, adapter, store)
    assert summary_2.total_runs == 1
    assert summary_2.executed_runs == 1
    assert summary_2.skipped_runs == 0

    assert store.report_path("shard_summary__synthetic__s0-1").is_file()
    assert store.report_path("shard_summary__synthetic__s2").is_file()
    assert store.load_report("shard_summary__synthetic__s0-1")["seeds"] == [0, 1]
    assert store.load_report("shard_summary__synthetic__s2")["seeds"] == [2]

    assert s0_path.read_bytes() == s0_bytes
    assert s1_path.read_bytes() == s1_bytes
    assert s0_path.stat().st_mtime_ns == 1_700_000_000_000_000_000
    assert s1_path.stat().st_mtime_ns == 1_700_000_000_000_000_000


def test_sweep_shard_skip_on_resume_preserves_completed_json_and_runs_missing(
    tmp_path: Path,
) -> None:
    adapter = SyntheticDatasetAdapter(
        image_size=32,
        num_classes=9,
        train_pool_size=16,
        val_size=4,
        test_size=4,
    )
    store = LocalArtifactStore(root=tmp_path)

    initial_cfg = SweepShardConfig(
        dataset="synthetic",
        seeds=(0,),
        arms=("Short",),
        sample_sizes=(8,),
        steps=1,
        batch_size=4,
        image_size=32,
        num_classes=9,
        device="cpu",
    )
    run_sweep_shard(initial_cfg, adapter, store)

    finished_id = "synthetic__Short__n8__s0"
    finished_path = store.metrics_path(finished_id)
    os.utime(finished_path, (1_700_000_000, 1_700_000_000))
    finished_bytes = finished_path.read_bytes()

    wider_cfg = SweepShardConfig(
        dataset="synthetic",
        seeds=(0, 1),
        arms=("Short", "Narrow"),
        sample_sizes=(8,),
        steps=1,
        batch_size=4,
        image_size=32,
        num_classes=9,
        device="cpu",
        resume=True,
    )
    resumed = run_sweep_shard(wider_cfg, adapter, store)
    assert resumed.total_runs == 4
    assert resumed.skipped_runs == 1
    assert resumed.executed_runs == 3
    assert resumed.skipped_run_ids == (finished_id,)
    assert finished_path.read_bytes() == finished_bytes
    assert finished_path.stat().st_mtime_ns == 1_700_000_000_000_000_000

    all_skipped = run_sweep_shard(wider_cfg, adapter, store)
    assert all_skipped.skipped_runs == 4
    assert all_skipped.executed_runs == 0

    rerun_cfg = SweepShardConfig(
        dataset="synthetic",
        seeds=(0,),
        arms=("Short",),
        sample_sizes=(8,),
        steps=1,
        batch_size=4,
        image_size=32,
        num_classes=9,
        device="cpu",
        resume=False,
    )
    overwritten = run_sweep_shard(rerun_cfg, adapter, store)
    assert overwritten.executed_runs == 1
    assert overwritten.skipped_runs == 0
    assert finished_path.stat().st_mtime_ns != 1_700_000_000_000_000_000


def test_sweep_shard_records_divergent_run_continues_and_retries_it_on_resume(
    tmp_path: Path,
) -> None:
    adapter = _DivergingOnceAdapter(
        SyntheticDatasetAdapter(
            image_size=32,
            num_classes=9,
            train_pool_size=16,
            val_size=4,
            test_size=4,
        )
    )
    store = LocalArtifactStore(root=tmp_path)
    config = SweepShardConfig(
        dataset="synthetic",
        seeds=(0,),
        arms=("Short", "Narrow"),
        sample_sizes=(8,),
        steps=1,
        batch_size=4,
        image_size=32,
        num_classes=9,
        device="cpu",
        resume=True,
    )
    diverged_id = "synthetic__Short__n8__s0"
    finished_id = "synthetic__Narrow__n8__s0"

    summary = run_sweep_shard(config, adapter, store)

    assert summary.total_runs == 2
    assert summary.executed_runs == 2
    assert summary.diverged_runs == 1
    assert summary.diverged_run_errors == {
        diverged_id: "final_train_loss must be finite, got nan"
    }
    assert [result.run_id for result in summary.results] == [finished_id]
    assert summary.retained_checkpoint_run_ids == (finished_id,)
    assert summary.missing_checkpoint_run_ids == ()
    assert store.has_metrics(diverged_id) is False
    assert store.has_metrics(finished_id) is True
    saved = store.load_report("shard_summary__synthetic__s0")
    assert saved["diverged_run_errors"] == {
        diverged_id: "final_train_loss must be finite, got nan"
    }

    resumed = run_sweep_shard(config, adapter, store)

    assert resumed.skipped_run_ids == (finished_id,)
    assert resumed.executed_run_ids == (diverged_id,)
    assert resumed.diverged_runs == 0
    assert resumed.diverged_run_errors == {}
    assert store.has_metrics(diverged_id) is True


def test_sweep_shard_divergent_rerun_removes_superseded_metrics_and_checkpoint(
    tmp_path: Path,
) -> None:
    base_adapter = SyntheticDatasetAdapter(
        image_size=32,
        num_classes=9,
        train_pool_size=16,
        val_size=4,
        test_size=4,
    )
    store = LocalArtifactStore(root=tmp_path)
    config = SweepShardConfig(
        dataset="synthetic",
        seeds=(0,),
        arms=("Short",),
        sample_sizes=(8,),
        steps=1,
        batch_size=4,
        image_size=32,
        num_classes=9,
        device="cpu",
        resume=False,
    )
    run_id = "synthetic__Short__n8__s0"
    run_sweep_shard(config, base_adapter, store)
    assert store.has_metrics(run_id) is True
    assert store.has_checkpoint(run_id) is True

    rerun = run_sweep_shard(config, _DivergingOnceAdapter(base_adapter), store)

    assert rerun.diverged_runs == 1
    assert store.has_metrics(run_id) is False
    assert store.has_checkpoint(run_id) is False


def test_sweep_shard_recovers_from_tmp_files_truncated_json_and_incomplete_payload(
    tmp_path: Path,
) -> None:
    adapter = SyntheticDatasetAdapter(
        image_size=32,
        num_classes=9,
        train_pool_size=16,
        val_size=4,
        test_size=4,
    )
    store = LocalArtifactStore(root=tmp_path)
    store.metrics_dir.mkdir(parents=True, exist_ok=True)
    store.checkpoints_dir.mkdir(parents=True, exist_ok=True)

    (store.metrics_dir / ".synthetic__Short__n8__s0.partial.tmp").write_text(
        '{"run_id": "synthetic__Short__n8__s0"}',
        encoding="utf-8",
    )
    (store.checkpoints_dir / ".synthetic__Short__n8__s0.partial.tmp").write_bytes(b"partial")
    store.metrics_path("synthetic__Short__n8__s1").write_text(
        '{"run_id": "synthetic__Short__n8__s1", "val_acc": ',
        encoding="utf-8",
    )
    store.metrics_path("synthetic__Short__n8__s2").write_text(
        '{"run_id": "synthetic__Short__n8__s2"}',
        encoding="utf-8",
    )

    config = SweepShardConfig(
        dataset="synthetic",
        seeds=(0, 1, 2),
        arms=("Short",),
        sample_sizes=(8,),
        steps=1,
        batch_size=4,
        image_size=32,
        num_classes=9,
        device="cpu",
        resume=True,
    )
    summary = run_sweep_shard(config, adapter, store)
    assert summary.executed_runs == 3
    assert summary.skipped_runs == 0
    for seed in (0, 1, 2):
        run_id = f"synthetic__Short__n8__s{seed}"
        reloaded = RunResult.from_dict(store.load_metrics(run_id))
        assert reloaded.run_id == run_id
        assert reloaded.steps_completed == 1
        assert reloaded.test_acc is not None


def test_checkpoint_retention_truthfulness_and_probe_size_validation(tmp_path: Path) -> None:
    adapter = SyntheticDatasetAdapter(
        image_size=32,
        num_classes=9,
        train_pool_size=24,
        val_size=4,
        test_size=4,
    )
    run_ids = (
        "synthetic__Short__n8__s0",
        "synthetic__Short__n12__s0",
        "synthetic__Short__n16__s0",
    )

    with pytest.raises(ValueError, match="probe_sample_sizes"):
        SweepShardConfig(
            dataset="synthetic",
            seeds=(0,),
            arms=("Short",),
            sample_sizes=(8, 16),
            probe_sample_sizes=(99,),
            checkpoint_retention="probe_targets",
        )

    store_all = LocalArtifactStore(root=tmp_path / "all")
    summary_all = run_sweep_shard(
        SweepShardConfig(
            dataset="synthetic",
            seeds=(0,),
            arms=("Short",),
            sample_sizes=(8, 12, 16),
            steps=1,
            batch_size=4,
            image_size=32,
            num_classes=9,
            device="cpu",
            checkpoint_retention="all",
        ),
        adapter,
        store_all,
    )
    assert summary_all.retained_sample_sizes == (8, 12, 16)
    assert summary_all.retained_checkpoint_run_ids == run_ids
    assert summary_all.missing_checkpoint_run_ids == ()

    resumed_narrow_retention = run_sweep_shard(
        SweepShardConfig(
            dataset="synthetic",
            seeds=(0,),
            arms=("Short",),
            sample_sizes=(8, 12, 16),
            steps=1,
            batch_size=4,
            image_size=32,
            num_classes=9,
            device="cpu",
            resume=True,
            checkpoint_retention="probe_targets",
        ),
        adapter,
        store_all,
    )
    assert resumed_narrow_retention.skipped_runs == 3
    assert store_all.has_checkpoint(run_ids[1]) is True
    assert resumed_narrow_retention.retained_checkpoint_run_ids == run_ids

    store_probe = LocalArtifactStore(root=tmp_path / "probe_default")
    summary_probe = run_sweep_shard(
        SweepShardConfig(
            dataset="synthetic",
            seeds=(0,),
            arms=("Short",),
            sample_sizes=(8, 12, 16),
            steps=1,
            batch_size=4,
            image_size=32,
            num_classes=9,
            device="cpu",
            checkpoint_retention="probe_targets",
        ),
        adapter,
        store_probe,
    )
    assert summary_probe.retained_checkpoint_run_ids == (run_ids[0], run_ids[2])
    assert summary_probe.deleted_checkpoint_run_ids == (run_ids[1],)
    assert store_probe.has_checkpoint(run_ids[0]) is True
    assert store_probe.has_checkpoint(run_ids[1]) is False
    assert store_probe.has_checkpoint(run_ids[2]) is True

    store_probe.delete_checkpoint(run_ids[2])
    missing_summary = run_sweep_shard(
        SweepShardConfig(
            dataset="synthetic",
            seeds=(0,),
            arms=("Short",),
            sample_sizes=(8, 12, 16),
            steps=1,
            batch_size=4,
            image_size=32,
            num_classes=9,
            device="cpu",
            resume=True,
            checkpoint_retention="probe_targets",
        ),
        adapter,
        store_probe,
    )
    assert missing_summary.retained_checkpoint_run_ids == (run_ids[0],)
    assert missing_summary.missing_checkpoint_run_ids == (run_ids[2],)


def test_shard_cli_supports_lr_per_arm_report_name_and_pilot_thresholds(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    expected_exports = (
        "CheckpointRetention",
        "GoDecision",
        "PilotCandidateResult",
        "PilotReport",
        "PilotShardConfig",
        "ShardRunSummary",
        "SweepShardConfig",
        "run_pilot_shard",
        "run_sweep_shard",
    )
    for name in expected_exports:
        assert hasattr(looped_convnext, name)
        assert name in looped_convnext.__all__
    for removed_const in (
        "CIFAR10_SWEEP_SAMPLE_SIZES",
        "DEFAULT_PILOT_LRS",
        "DEFAULT_PILOT_RESIDUAL_SCALES",
        "DEFAULT_SWEEP_ARMS",
        "PATHMNIST_SWEEP_SAMPLE_SIZES",
    ):
        assert removed_const not in looped_convnext.__all__

    sweep_out = tmp_path / "sweep_out"
    sweep_spec = ColabJobSpec(
        dataset="synthetic",
        mode="sweep",
        seeds=(0, 1),
        drive_mount_path=str(tmp_path),
        drive_output_dir=str(sweep_out),
        resume=True,
        precision="auto",
        extra_args=(
            "--device",
            "cpu",
            "--arms",
            "Short,Narrow",
            "--sample-sizes",
            "8",
            "--lr-per-arm",
            "Short=2e-3,Narrow=5e-4",
            "--steps",
            "1",
            "--batch-size",
            "4",
            "--image-size",
            "32",
            "--num-classes",
            "9",
            "--checkpoint-retention",
            "probe_targets",
        ),
    )
    sweep_cmd = build_remote_runner_command(sweep_spec)
    assert sweep_cmd[:3] == ("python", "-m", "looped_convnext.shard_cli")
    assert shard_cli_main(sweep_cmd[3:]) == 0
    sweep_payload: dict[str, Any] = json.loads(capsys.readouterr().out)
    assert sweep_payload["total_runs"] == 4
    sweep_store = LocalArtifactStore(root=sweep_out)
    assert sweep_store.report_path("shard_summary__synthetic__s0-1").is_file()
    assert sweep_store.load_metrics("synthetic__Short__n8__s0")["config"]["lr"] == pytest.approx(
        2e-3
    )
    assert sweep_store.load_metrics("synthetic__Narrow__n8__s0")["config"]["lr"] == pytest.approx(
        5e-4
    )

    pilot_out = tmp_path / "pilot_out"
    pilot_spec = ColabJobSpec(
        dataset="synthetic",
        mode="pilot",
        seeds=(0,),
        drive_mount_path=str(tmp_path),
        drive_output_dir=str(pilot_out),
        resume=False,
        precision="auto",
        extra_args=(
            "--device",
            "cpu",
            "--arms",
            "Short,Looped",
            "--sample-sizes",
            "8",
            "--pilot-lrs",
            "5e-4,1e-3",
            "--pilot-residual-scales",
            "1.0,1/R",
            "--steps",
            "1",
            "--batch-size",
            "4",
            "--image-size",
            "32",
            "--num-classes",
            "9",
            "--min-val-acc",
            "0.0",
            "--projected-sweep-runs",
            "40",
            "--max-estimated-sweep-hours",
            "12.0",
            "--max-vram-mb",
            "14000.0",
            "--report-name",
            "custom_pilot_gate",
        ),
    )
    pilot_cmd = build_remote_runner_command(pilot_spec)
    assert shard_cli_main(pilot_cmd[3:]) == 0
    pilot_payload = json.loads(capsys.readouterr().out)
    assert pilot_payload["go_decision"] == "go"
    assert pilot_payload["projected_sweep_runs"] == 40
    assert pilot_payload["total_runs"] == 6
    pilot_store = LocalArtifactStore(root=pilot_out)
    assert pilot_store.report_path("custom_pilot_gate").is_file()
    assert not pilot_store.checkpoints_dir.exists() or list(
        pilot_store.checkpoints_dir.glob("*.pt")
    ) == []

    bad_exit = shard_cli_main(
        [
            "--dataset",
            "synthetic",
            "--mode",
            "sweep",
            "--seeds",
            "bad",
            "--output-dir",
            str(tmp_path / "bad_out"),
        ]
    )
    assert bad_exit == 2
    assert "error:" in capsys.readouterr().err
