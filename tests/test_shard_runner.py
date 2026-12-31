"""Seam tests for resumable Pilot and Sweep Shard orchestration."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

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

    assert store.checkpoint_path(result.run_id).is_file()
    store.delete_checkpoint(result.run_id)
    assert not store.checkpoint_path(result.run_id).exists()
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


def test_pilot_shard_sweeps_lrs_and_residual_scales_and_writes_go_no_go_report(
    tmp_path: Path,
) -> None:
    config = PilotShardConfig(
        dataset="synthetic",
        seeds=(0,),
        arms=("Short", "Looped"),
        sample_sizes=(8,),
        lrs=(5e-4, 1e-3),
        residual_scales=("1.0", "1/R"),
        steps=1,
        batch_size=4,
        image_size=32,
        num_classes=9,
        device="cpu",
    )
    adapter = SyntheticDatasetAdapter(
        image_size=32,
        num_classes=9,
        train_pool_size=16,
        val_size=4,
        test_size=4,
    )
    store = LocalArtifactStore(root=tmp_path)

    report = run_pilot_shard(config, adapter, store)

    expected_ids = (
        "synthetic__Short__n8__s0__pilot__lr0p0005__rs1p0",
        "synthetic__Short__n8__s0__pilot__lr0p001__rs1p0",
        "synthetic__Looped__n8__s0__pilot__lr0p0005__rs1p0",
        "synthetic__Looped__n8__s0__pilot__lr0p001__rs1p0",
        "synthetic__Looped__n8__s0__pilot__lr0p0005__rs1overR",
        "synthetic__Looped__n8__s0__pilot__lr0p001__rs1overR",
    )
    assert tuple(c.run_id for c in report.candidates) == expected_ids
    assert report.total_runs == 6
    assert report.executed_runs == 6
    assert report.skipped_runs == 0
    assert report.seconds_per_run_mean > 0.0
    assert report.seconds_per_run_max >= report.seconds_per_run_mean
    assert report.peak_vram_mb_max is None
    assert report.projected_sweep_runs == 100
    assert report.estimated_sweep_hours == pytest.approx(
        report.seconds_per_run_mean * 100.0 / 3600.0
    )
    assert set(report.best_val_acc_per_arm) == {"Short", "Looped"}
    for arm in ("Short", "Looped"):
        arm_max = max(c.ema_val_acc for c in report.candidates if c.arm == arm)
        assert report.best_val_acc_per_arm[arm] == pytest.approx(arm_max)
    assert set(report.recommended_lr_per_arm) == {"Short", "Looped"}
    assert all(lr in (5e-4, 1e-3) for lr in report.recommended_lr_per_arm.values())
    assert report.recommended_residual_scale in ("1.0", "1/R")
    assert report.go_decision == "go"
    assert report.no_go_reasons == ()

    for run_id in expected_ids:
        payload = store.load_metrics(run_id)
        assert payload["mode"] == "pilot"
        assert payload["test_loss"] is None
        assert payload["test_acc"] is None
        assert payload["ema_test_loss"] is None
        assert payload["ema_test_acc"] is None
        assert payload["peak_vram_mb"] is None
        assert not store.checkpoint_path(run_id).exists()

    saved_report = store.load_report("pilot_report")
    assert saved_report["total_runs"] == 6
    assert saved_report["go_decision"] == "go"
    assert saved_report["recommended_residual_scale"] == report.recommended_residual_scale
    assert saved_report["recommended_lr_per_arm"] == report.recommended_lr_per_arm

    pinned_path = store.metrics_path(expected_ids[0])
    os.utime(pinned_path, (1_700_000_000, 1_700_000_000))
    pinned_mtime_ns = pinned_path.stat().st_mtime_ns

    no_go_config = PilotShardConfig(
        dataset="synthetic",
        seeds=(0,),
        arms=("Short", "Looped"),
        sample_sizes=(8,),
        lrs=(5e-4, 1e-3),
        residual_scales=("1.0", "1/R"),
        steps=1,
        batch_size=4,
        image_size=32,
        num_classes=9,
        device="cpu",
        resume=True,
        max_estimated_sweep_hours=1e-9,
    )
    resumed_report = run_pilot_shard(no_go_config, adapter, store)
    assert resumed_report.skipped_runs == 6
    assert resumed_report.executed_runs == 0
    assert pinned_path.stat().st_mtime_ns == pinned_mtime_ns
    assert resumed_report.go_decision == "no-go"
    assert len(resumed_report.no_go_reasons) >= 1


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


def test_sweep_shard_executes_disjoint_seed_shards_into_shared_store(tmp_path: Path) -> None:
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

    assert s0_path.read_bytes() == s0_bytes
    assert s1_path.read_bytes() == s1_bytes
    assert s0_path.stat().st_mtime_ns == 1_700_000_000_000_000_000
    assert s1_path.stat().st_mtime_ns == 1_700_000_000_000_000_000

    for seed in (0, 1, 2):
        run_id = f"synthetic__Short__n8__s{seed}"
        reloaded = RunResult.from_dict(store.load_metrics(run_id))
        assert reloaded.mode == "sweep"
        assert reloaded.test_acc is not None
        assert reloaded.ema_test_acc is not None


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


def test_checkpoint_retention_policies_preserve_all_metrics_and_filter_pt_files(
    tmp_path: Path,
) -> None:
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
    for run_id in run_ids:
        assert store_all.has_metrics(run_id)
        assert store_all.checkpoint_path(run_id).is_file()

    store_probe_default = LocalArtifactStore(root=tmp_path / "probe_default")
    summary_probe_default = run_sweep_shard(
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
        store_probe_default,
    )
    assert summary_probe_default.retained_sample_sizes == (8, 16)
    for run_id in run_ids:
        assert store_probe_default.has_metrics(run_id)
    assert store_probe_default.checkpoint_path(run_ids[0]).is_file()
    assert not store_probe_default.checkpoint_path(run_ids[1]).exists()
    assert store_probe_default.checkpoint_path(run_ids[2]).is_file()
    assert "model_state_dict" in store_probe_default.load_checkpoint(run_ids[0])
    assert "model_state_dict" in store_probe_default.load_checkpoint(run_ids[2])

    store_probe_explicit = LocalArtifactStore(root=tmp_path / "probe_explicit")
    summary_probe_explicit = run_sweep_shard(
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
            probe_sample_sizes=(12,),
        ),
        adapter,
        store_probe_explicit,
    )
    assert summary_probe_explicit.retained_sample_sizes == (12,)
    for run_id in run_ids:
        assert store_probe_explicit.has_metrics(run_id)
    assert not store_probe_explicit.checkpoint_path(run_ids[0]).exists()
    assert store_probe_explicit.checkpoint_path(run_ids[1]).is_file()
    assert not store_probe_explicit.checkpoint_path(run_ids[2]).exists()

    store_none = LocalArtifactStore(root=tmp_path / "none")
    summary_none = run_sweep_shard(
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
            checkpoint_retention="none",
        ),
        adapter,
        store_none,
    )
    assert summary_none.retained_sample_sizes == ()
    for run_id in run_ids:
        assert store_none.has_metrics(run_id)
        assert not store_none.checkpoint_path(run_id).exists()


def test_shard_cli_accepts_build_remote_runner_command_flags_in_sweep_and_pilot_modes(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    expected_exports = (
        "CIFAR10_SWEEP_SAMPLE_SIZES",
        "CheckpointRetention",
        "DEFAULT_PILOT_LRS",
        "DEFAULT_PILOT_RESIDUAL_SCALES",
        "DEFAULT_SWEEP_ARMS",
        "GoDecision",
        "PATHMNIST_SWEEP_SAMPLE_SIZES",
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
            "Short",
            "--sample-sizes",
            "8,12",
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
    sweep_payload = json.loads(capsys.readouterr().out)
    assert sweep_payload["total_runs"] == 4
    assert sweep_payload["executed_runs"] == 4
    sweep_store = LocalArtifactStore(root=sweep_out)
    assert sweep_store.report_path("shard_summary").is_file()
    for seed in (0, 1):
        for size in (8, 12):
            assert sweep_store.has_metrics(f"synthetic__Short__n{size}__s{seed}")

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
        ),
    )
    pilot_cmd = build_remote_runner_command(pilot_spec)
    assert shard_cli_main(pilot_cmd[3:]) == 0
    pilot_payload = json.loads(capsys.readouterr().out)
    assert pilot_payload["go_decision"] == "go"
    assert pilot_payload["total_runs"] == 6
    pilot_store = LocalArtifactStore(root=pilot_out)
    assert pilot_store.report_path("pilot_report").is_file()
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
