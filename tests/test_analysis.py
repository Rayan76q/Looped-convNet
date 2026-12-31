"""Seam tests for Shard result merging, statistical analysis, and defense figures."""

from __future__ import annotations

import csv
import json
import time
import warnings
from pathlib import Path
from typing import Any

import pytest

from looped_convnext.adapters.local_store import LocalArtifactStore
from looped_convnext.analysis import (
    AnalysisConfig,
    ShardMergeConflictError,
    compute_mcnemar_test,
    compute_paired_ci,
    evaluate_hypotheses,
    merge_shard_outputs,
    run_analysis,
)
from looped_convnext.analysis_cli import main as analysis_main
from looped_convnext.probes import (
    CalibrationMetrics,
    EarlyExitPassMetrics,
    PassCountPoint,
    PerImagePrediction,
    ProbeResult,
    ProbeTargetSplit,
    TrajectoryMetrics,
)
from looped_convnext.types import RunConfig, RunResult

ALL_ARMS: tuple[str, ...] = (
    "Distinct",
    "Looped",
    "Looped-SpatialUntied",
    "Narrow",
    "Short",
)


def _make_run_result(
    *,
    dataset: str = "pathmnist",
    arm: str = "Looped",
    sample_size: int = 450,
    seed: int = 0,
    mode: str = "sweep",
    ema_test_acc: float = 0.80,
    test_acc: float = 0.79,
    ema_val_acc: float = 0.81,
    val_acc: float = 0.80,
    param_count: int = 963_657,
    flops_per_image: int = 1_970_000_000,
    wall_seconds: float = 12.5,
) -> RunResult:
    cfg = RunConfig(
        dataset=dataset,
        arm=arm,
        sample_size=sample_size,
        seed=seed,
        steps=6000,
        batch_size=128,
        image_size=64 if dataset == "pathmnist" else 32,
        num_classes=9 if dataset == "pathmnist" else 10,
        mode="pilot" if mode == "pilot" else "sweep",
        device="cuda",
    )
    return RunResult(
        run_id=cfg.run_id,
        dataset=dataset,
        arm=arm,
        sample_size=sample_size,
        seed=seed,
        mode=cfg.mode,
        steps_completed=cfg.steps,
        param_count=param_count,
        flops_per_image=flops_per_image,
        resolved_precision="fp16",
        use_grad_scaler=True,
        final_train_loss=0.25,
        val_loss=0.45,
        val_acc=val_acc,
        ema_val_loss=0.42,
        ema_val_acc=ema_val_acc,
        test_loss=None if mode == "pilot" else 0.48,
        test_acc=None if mode == "pilot" else test_acc,
        ema_test_loss=None if mode == "pilot" else 0.44,
        ema_test_acc=None if mode == "pilot" else ema_test_acc,
        wall_seconds=wall_seconds,
        config=cfg.to_dict(),
        peak_vram_mb=1024.0,
    )


def _write_raw_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _make_prediction_pair(
    *,
    n11: int,
    n10: int,
    n01: int,
    n00: int,
) -> tuple[list[PerImagePrediction], list[PerImagePrediction]]:
    preds_a: list[PerImagePrediction] = []
    preds_b: list[PerImagePrediction] = []
    idx = 0
    for _ in range(n11):
        true_cls = idx % 3
        preds_a.append(PerImagePrediction(idx, true_cls, true_cls, 0.9))
        preds_b.append(PerImagePrediction(idx, true_cls, true_cls, 0.85))
        idx += 1
    for _ in range(n10):
        true_cls = idx % 3
        wrong_cls = (true_cls + 1) % 3
        preds_a.append(PerImagePrediction(idx, true_cls, true_cls, 0.8))
        preds_b.append(PerImagePrediction(idx, true_cls, wrong_cls, 0.7))
        idx += 1
    for _ in range(n01):
        true_cls = idx % 3
        wrong_cls = (true_cls + 1) % 3
        preds_a.append(PerImagePrediction(idx, true_cls, wrong_cls, 0.65))
        preds_b.append(PerImagePrediction(idx, true_cls, true_cls, 0.85))
        idx += 1
    for _ in range(n00):
        true_cls = idx % 3
        wrong_cls = (true_cls + 1) % 3
        preds_a.append(PerImagePrediction(idx, true_cls, wrong_cls, 0.5))
        preds_b.append(PerImagePrediction(idx, true_cls, wrong_cls, 0.55))
        idx += 1
    return preds_a, preds_b


def _make_probe_result(
    *,
    dataset: str = "pathmnist",
    arm: str = "Looped",
    sample_size: int = 450,
    seed: int = 0,
    predictions: tuple[PerImagePrediction, ...],
    stage3_passes: int = 6,
    early_exit_offset: float = 0.0,
    target_split: ProbeTargetSplit = "test",
    use_ema: bool = True,
    probe_id_override: str | None = None,
) -> ProbeResult:
    run = _make_run_result(dataset=dataset, arm=arm, sample_size=sample_size, seed=seed)
    weights_tag = "ema" if use_ema else "online"
    probe_id = probe_id_override or f"{run.run_id}__{target_split}__{weights_tag}"
    early_exit = tuple(
        EarlyExitPassMetrics(
            pass_number=p,
            accuracy=min(0.95, 0.55 + 0.05 * p + early_exit_offset),
            loss=max(0.1, 1.2 - 0.1 * p),
        )
        for p in range(1, stage3_passes + 1)
    )
    cosines = tuple(0.3 + 0.05 * i for i in range(max(0, stage3_passes - 1)))
    norms = tuple(1.5 - 0.1 * i for i in range(stage3_passes))
    calibration = CalibrationMetrics(
        fitted_temperature=1.35 if arm == "Looped" else 1.55,
        num_bins=15,
        val_nll_before=0.52,
        val_nll_after=0.44,
        val_ece_before=0.09,
        val_ece_after=0.03,
        target_nll_before=0.55,
        target_nll_after=0.46,
        target_ece_before=0.11 if arm == "Looped" else 0.14,
        target_ece_after=0.04 if arm == "Looped" else 0.06,
    )
    curve = (
        PassCountPoint(
            passes=stage3_passes,
            residual_multiplier=1.0,
            spatial_policy="shared",
            accuracy=early_exit[-1].accuracy,
            loss=early_exit[-1].loss,
        ),
    )
    return ProbeResult(
        probe_id=probe_id,
        run_id=run.run_id,
        dataset=dataset,
        arm=arm,
        sample_size=sample_size,
        seed=seed,
        residual_scale="1.0",
        target_split=target_split,
        use_ema=use_ema,
        stage3_passes=stage3_passes,
        stage3_residual_multiplier=1.0,
        target_accuracy=early_exit[-1].accuracy,
        target_loss=early_exit[-1].loss,
        trajectory=TrajectoryMetrics(
            stage3_passes=stage3_passes,
            early_exit=early_exit,
            consecutive_cosines=cosines,
            residual_norms=norms,
            straightness=0.82 if arm == "Looped" else 0.65,
        ),
        extra_pass_curve=curve,
        euler_refinement_curve=curve,
        calibration=calibration,
        predictions=predictions,
        wall_seconds=1.2,
        config=run.config,
    )


def test_merge_shard_outputs_disjoint_order_independent_and_overlapping(tmp_path: Path) -> None:
    shard_a = LocalArtifactStore(tmp_path / "shard_a")
    shard_b = LocalArtifactStore(tmp_path / "shard_b")
    sample_sizes = (450, 89996)

    for arm in ALL_ARMS:
        for size in sample_sizes:
            for seed in (0, 1, 2):
                result = _make_run_result(arm=arm, sample_size=size, seed=seed)
                shard_a.save_metrics(result.run_id, result.to_dict())
            for seed in (3, 4):
                result = _make_run_result(arm=arm, sample_size=size, seed=seed)
                shard_b.save_metrics(result.run_id, result.to_dict())

    merged_ab = merge_shard_outputs(
        [shard_a, shard_b],
        dataset="pathmnist",
        expected_arms=ALL_ARMS,
        expected_sample_sizes=sample_sizes,
        expected_seeds=(0, 1, 2, 3, 4),
    )
    merged_ba = merge_shard_outputs(
        [shard_b, shard_a],
        dataset="pathmnist",
        expected_arms=ALL_ARMS,
        expected_sample_sizes=sample_sizes,
        expected_seeds=(0, 1, 2, 3, 4),
    )

    assert len(merged_ab.runs) == 50
    assert len(merged_ab.expected_run_ids) == 50
    assert merged_ab.missing_run_ids == ()
    assert merged_ab.unexpected_run_ids == ()
    assert merged_ab.duplicate_identical_ids == ()
    assert merged_ab.conflicts == ()
    assert merged_ab.to_dict() == merged_ba.to_dict()

    # Overlapping stores pointing to the same physical files do not falsely flag duplicates.
    root_store = LocalArtifactStore(tmp_path)
    overlap = merge_shard_outputs(
        [root_store, shard_a],
        dataset="pathmnist",
        expected_arms=ALL_ARMS,
        expected_sample_sizes=sample_sizes,
        expected_seeds=(0, 1, 2, 3, 4),
    )
    assert overlap.duplicate_identical_ids == ()
    assert len(overlap.runs) == 50

    with pytest.raises(ValueError, match="duplicates"):
        merge_shard_outputs(
            [shard_a],
            dataset="pathmnist",
            expected_arms=("Looped", "Looped"),
            expected_sample_sizes=(450,),
            expected_seeds=(0,),
        )


def test_merge_shard_outputs_deduplicates_identical_and_detects_conflicts(tmp_path: Path) -> None:
    shard_a = LocalArtifactStore(tmp_path / "shard_a")
    shard_b = LocalArtifactStore(tmp_path / "shard_b")

    same = _make_run_result(arm="Looped", sample_size=450, seed=0, ema_test_acc=0.80)
    shard_a.save_metrics(same.run_id, same.to_dict())
    shard_b.save_metrics(same.run_id, same.to_dict())

    dup_only = merge_shard_outputs(
        [shard_a, shard_b],
        dataset="pathmnist",
        expected_arms=("Looped", "Distinct"),
        expected_sample_sizes=(450,),
        expected_seeds=(0, 1),
    )
    assert len(dup_only.runs) == 1
    assert dup_only.duplicate_identical_ids == ("pathmnist__Looped__n450__s0",)
    assert dup_only.conflicts == ()
    assert dup_only.missing_run_ids == (
        "pathmnist__Distinct__n450__s0",
        "pathmnist__Distinct__n450__s1",
        "pathmnist__Looped__n450__s1",
    )

    conflict_a = _make_run_result(arm="Distinct", sample_size=450, seed=1, ema_test_acc=0.70)
    conflict_b = _make_run_result(arm="Distinct", sample_size=450, seed=1, ema_test_acc=0.75)
    shard_a.save_metrics(conflict_a.run_id, conflict_a.to_dict())
    shard_b.save_metrics(conflict_b.run_id, conflict_b.to_dict())

    with pytest.raises(ShardMergeConflictError) as exc_info:
        merge_shard_outputs(
            [shard_a, shard_b],
            dataset="pathmnist",
            expected_arms=("Looped", "Distinct"),
            expected_sample_sizes=(450,),
            expected_seeds=(0, 1),
        )
    assert len(exc_info.value.conflicts) == 1
    conflict = exc_info.value.conflicts[0]
    assert conflict.artifact_kind == "metrics"
    assert conflict.artifact_id == "pathmnist__Distinct__n450__s1"
    assert conflict.differing_fields == ("ema_test_acc",)


def test_merge_shard_outputs_filters_probes_and_flags_key_conflicts(tmp_path: Path) -> None:
    shard_a = LocalArtifactStore(tmp_path / "shard_a")
    shard_b = LocalArtifactStore(tmp_path / "shard_b")
    preds_a, _ = _make_prediction_pair(n11=2, n10=1, n01=1, n00=0)

    test_ema = _make_probe_result(
        arm="Looped",
        sample_size=450,
        seed=0,
        predictions=tuple(preds_a),
        target_split="test",
        use_ema=True,
    )
    val_ema = _make_probe_result(
        arm="Looped",
        sample_size=450,
        seed=0,
        predictions=tuple(preds_a),
        target_split="val",
        use_ema=True,
    )
    test_online = _make_probe_result(
        arm="Looped",
        sample_size=450,
        seed=0,
        predictions=tuple(preds_a),
        target_split="test",
        use_ema=False,
    )
    shard_a.save_probe(test_ema.probe_id, test_ema.to_dict())
    shard_a.save_probe(val_ema.probe_id, val_ema.to_dict())
    shard_a.save_probe(test_online.probe_id, test_online.to_dict())

    merged = merge_shard_outputs(
        [shard_a],
        dataset="pathmnist",
        probe_target_split="test",
        probe_use_ema=True,
        expected_arms=("Looped",),
        expected_sample_sizes=(450,),
        expected_seeds=(0,),
    )
    assert [probe.probe_id for probe in merged.probes] == [test_ema.probe_id]

    duplicate_custom = _make_probe_result(
        arm="Looped",
        sample_size=450,
        seed=0,
        predictions=tuple(preds_a),
        target_split="test",
        use_ema=True,
        probe_id_override="custom__looped__copy",
    )
    shard_b.save_probe(duplicate_custom.probe_id, duplicate_custom.to_dict())
    with pytest.raises(ShardMergeConflictError, match="key conflict"):
        merge_shard_outputs(
            [shard_a, shard_b],
            dataset="pathmnist",
            probe_target_split="test",
            probe_use_ema=True,
            expected_arms=("Looped",),
            expected_sample_sizes=(450,),
            expected_seeds=(0,),
        )


def test_merge_shard_outputs_rejects_nonfinite_json_and_stem_mismatch(tmp_path: Path) -> None:
    bad_nan_dir = tmp_path / "bad_nan"
    run = _make_run_result(arm="Looped", sample_size=450, seed=0)
    payload = run.to_dict()
    payload["ema_test_acc"] = float("nan")
    _write_raw_json(bad_nan_dir / "metrics" / f"{run.run_id}.json", payload)

    with pytest.raises(ValueError, match="non-finite"):
        merge_shard_outputs([LocalArtifactStore(bad_nan_dir)], dataset="pathmnist")

    bad_stem_dir = tmp_path / "bad_stem"
    _write_raw_json(bad_stem_dir / "metrics" / "wrong_name.json", run.to_dict())
    with pytest.raises(ValueError, match="mismatch"):
        merge_shard_outputs([LocalArtifactStore(bad_stem_dir)], dataset="pathmnist")


def test_compute_paired_ci_matches_exact_analytical_student_t_literals() -> None:
    ci_df4 = compute_paired_ci(
        (82.0, 83.0, 84.0, 85.0, 86.0),
        (80.0, 80.0, 80.0, 80.0, 80.0),
        seeds=(0, 1, 2, 3, 4),
        confidence=0.95,
    )
    assert ci_df4.n_seeds == 5
    assert ci_df4.seeds == (0, 1, 2, 3, 4)
    assert ci_df4.per_seed_diffs_pp == (2.0, 3.0, 4.0, 5.0, 6.0)
    assert ci_df4.mean_diff_pp == pytest.approx(4.0, abs=1e-12)
    assert ci_df4.std_diff_pp == pytest.approx(1.5811388300841898, abs=1e-12)
    assert ci_df4.se_diff_pp == pytest.approx(0.7071067811865476, abs=1e-12)
    assert ci_df4.t_critical == pytest.approx(2.7764451051977987, abs=1e-9)
    assert ci_df4.ci_low_pp == pytest.approx(2.036756838522439, abs=1e-9)
    assert ci_df4.ci_high_pp == pytest.approx(5.9632431614775605, abs=1e-9)

    ci_df1 = compute_paired_ci((10.0, 12.0), (8.0, 8.0), confidence=0.95)
    assert ci_df1.t_critical == pytest.approx(12.706204736174707, abs=1e-9)

    ci_df2 = compute_paired_ci((1.0, 2.0, 3.0), (0.0, 0.0, 0.0), confidence=0.95)
    assert ci_df2.t_critical == pytest.approx(4.302652729911275, abs=1e-9)

    ci_zero = compute_paired_ci((5.0, 5.0, 5.0), (2.0, 2.0, 2.0), confidence=0.95)
    assert ci_zero.std_diff_pp == 0.0
    assert ci_zero.ci_low_pp == 3.0
    assert ci_zero.ci_high_pp == 3.0


def test_compute_paired_ci_validates_inputs() -> None:
    with pytest.raises(ValueError, match="at least 2"):
        compute_paired_ci((1.0,), (0.0,))
    with pytest.raises(ValueError, match="matching length"):
        compute_paired_ci((1.0, 2.0), (0.0, 1.0, 2.0))
    with pytest.raises(ValueError, match="finite"):
        compute_paired_ci((1.0, float("nan")), (0.0, 1.0))
    with pytest.raises(ValueError, match="confidence"):
        compute_paired_ci((1.0, 2.0), (0.0, 1.0), confidence=1.0)


def test_compute_mcnemar_test_matches_exact_binomial_reference_literals() -> None:
    preds_a, preds_b = _make_prediction_pair(n11=20, n10=10, n01=2, n00=8)
    result = compute_mcnemar_test(
        preds_a,
        list(reversed(preds_b)),
        arm_a="Looped",
        arm_b="Distinct",
    )
    assert result.arm_a == "Looped"
    assert result.arm_b == "Distinct"
    assert result.total_images == 40
    assert result.both_correct == 20
    assert result.a_only_correct == 10
    assert result.b_only_correct == 2
    assert result.both_wrong == 8
    assert result.discordant_pairs == 12
    assert result.acc_a == pytest.approx(0.75, abs=1e-12)
    assert result.acc_b == pytest.approx(0.55, abs=1e-12)
    assert result.diff_pp == pytest.approx(20.0, abs=1e-12)
    assert result.exact_p_value == pytest.approx(79.0 / 2048.0, abs=1e-12)
    assert sum(entry.a_only_correct for entry in result.per_class_discordance) == 10
    assert sum(entry.b_only_correct for entry in result.per_class_discordance) == 2

    tie_a, tie_b = _make_prediction_pair(n11=5, n10=5, n01=5, n00=5)
    assert compute_mcnemar_test(tie_a, tie_b).exact_p_value == 1.0

    zero_a, zero_b = _make_prediction_pair(n11=10, n10=0, n01=0, n00=2)
    assert compute_mcnemar_test(zero_a, zero_b).exact_p_value == 1.0

    b_wins_a, b_wins_b = _make_prediction_pair(n11=4, n10=0, n01=8, n00=0)
    assert compute_mcnemar_test(b_wins_a, b_wins_b).exact_p_value == pytest.approx(
        0.0078125, abs=1e-12
    )

    large_a, large_b = _make_prediction_pair(n11=100, n10=800, n01=700, n00=100)
    res_ab = compute_mcnemar_test(large_a, large_b)
    res_ba = compute_mcnemar_test(large_b, large_a)
    assert res_ab.exact_p_value == pytest.approx(0.0105592554667115, abs=1e-12)
    assert res_ab.exact_p_value == pytest.approx(res_ba.exact_p_value, abs=1e-12)


def test_compute_mcnemar_test_rejects_misaligned_indices_or_labels() -> None:
    preds_a, preds_b = _make_prediction_pair(n11=2, n10=1, n01=1, n00=0)
    bad_idx = [
        PerImagePrediction(p.index + 1, p.true_label, p.predicted_label, p.calibrated_confidence)
        for p in preds_b
    ]
    with pytest.raises(ValueError, match="indices"):
        compute_mcnemar_test(preds_a, bad_idx)

    bad_label = list(preds_b)
    first = bad_label[0]
    bad_label[0] = PerImagePrediction(
        first.index, first.true_label + 1, first.predicted_label, first.calibrated_confidence
    )
    with pytest.raises(ValueError, match="true_label"):
        compute_mcnemar_test(preds_a, bad_label)


def _build_runs_from_acc_map(
    acc_by_arm_and_size: dict[tuple[str, int], tuple[float, ...]],
    *,
    dataset: str = "pathmnist",
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4),
) -> list[RunResult]:
    runs: list[RunResult] = []
    for (arm, sample_size), accs in acc_by_arm_and_size.items():
        for seed, acc_pct in zip(seeds, accs, strict=True):
            runs.append(
                _make_run_result(
                    dataset=dataset,
                    arm=arm,
                    sample_size=sample_size,
                    seed=seed,
                    ema_test_acc=acc_pct / 100.0,
                )
            )
    return runs


def test_evaluate_hypotheses_covers_all_verdict_states() -> None:
    confirmed_runs = _build_runs_from_acc_map(
        {
            ("Looped", 450): (75.0, 75.5, 76.0, 75.2, 75.8),
            ("Distinct", 450): (70.0, 70.0, 70.0, 70.0, 70.0),
            ("Narrow", 450): (71.0, 71.3, 71.7, 71.0, 71.5),
            ("Short", 450): (69.0, 69.3, 69.7, 69.0, 69.5),
            ("Looped", 89996): (88.0, 87.9, 88.1, 87.8, 88.2),
            ("Distinct", 89996): (90.0, 90.0, 90.0, 90.0, 90.0),
        }
    )
    verdicts_confirmed = evaluate_hypotheses(confirmed_runs, dataset="pathmnist")
    assert verdicts_confirmed["H1"].verdict == "confirmed"
    assert verdicts_confirmed["H2"].verdict == "confirmed"
    assert verdicts_confirmed["H3"].verdict == "confirmed"
    assert "full Sample Size" in verdicts_confirmed["H2"].statement

    refuted_runs = _build_runs_from_acc_map(
        {
            ("Looped", 450): (69.0, 69.2, 68.8, 69.1, 68.9),
            ("Distinct", 450): (70.0, 70.0, 70.0, 70.0, 70.0),
            ("Narrow", 450): (71.0, 71.1, 70.9, 71.2, 70.8),
            ("Short", 450): (70.0, 70.1, 69.9, 70.1, 70.0),
            ("Looped", 89996): (91.5, 91.6, 91.4, 91.5, 91.5),
            ("Distinct", 89996): (90.0, 90.0, 90.0, 90.0, 90.0),
        }
    )
    verdicts_refuted = evaluate_hypotheses(refuted_runs, dataset="pathmnist")
    assert verdicts_refuted["H1"].verdict == "refuted"
    assert verdicts_refuted["H2"].verdict == "refuted"
    assert verdicts_refuted["H3"].verdict == "refuted"

    inconclusive_runs = _build_runs_from_acc_map(
        {
            ("Looped", 450): (68.0, 76.0, 70.0, 75.0, 71.0),
            ("Distinct", 450): (70.0, 70.0, 70.0, 70.0, 70.0),
            ("Narrow", 450): (70.0, 71.0, 71.0, 71.0, 70.0),
            ("Short", 450): (70.0, 70.0, 70.0, 70.0, 70.0),
            ("Looped", 89996): (94.0, 86.0, 92.0, 87.0, 91.0),
            ("Distinct", 89996): (90.0, 90.0, 90.0, 90.0, 90.0),
        }
    )
    verdicts_inc = evaluate_hypotheses(inconclusive_runs, dataset="pathmnist")
    assert verdicts_inc["H1"].verdict == "inconclusive"
    assert verdicts_inc["H2"].verdict == "inconclusive"
    assert verdicts_inc["H3"].verdict == "inconclusive"


def test_evaluate_hypotheses_h3_conjunction_partial_bounds_and_single_seed() -> None:
    narrow_kills_h3 = _build_runs_from_acc_map(
        {
            ("Looped", 450): (72.0, 72.1, 71.9, 72.0, 72.2),
            ("Narrow", 450): (74.0, 74.1, 73.9, 74.2, 74.0),
            ("Short", 450): (65.0, 65.1, 64.9, 65.0, 65.1),
        }
    )
    assert evaluate_hypotheses(narrow_kills_h3, dataset="pathmnist")["H3"].verdict == "refuted"

    short_kills_h3 = _build_runs_from_acc_map(
        {
            ("Looped", 450): (72.0, 72.1, 71.9, 72.0, 72.2),
            ("Narrow", 450): (65.0, 65.1, 64.9, 65.0, 65.1),
            ("Short", 450): (74.0, 74.1, 73.9, 74.2, 74.0),
        }
    )
    assert evaluate_hypotheses(short_kills_h3, dataset="pathmnist")["H3"].verdict == "refuted"

    mixed_h3 = _build_runs_from_acc_map(
        {
            ("Looped", 450): (70.0, 74.0, 70.0, 74.0, 72.0),
            ("Narrow", 450): (60.0, 64.0, 60.0, 64.0, 62.0),
            ("Short", 450): (72.0, 72.0, 72.0, 72.0, 72.0),
        }
    )
    assert evaluate_hypotheses(mixed_h3, dataset="pathmnist")["H3"].verdict == "inconclusive"

    # Passing scarce_sample_size=450 on partial (450, 9000) keeps default full_n=89996.
    partial_pathmnist = _build_runs_from_acc_map(
        {
            ("Looped", 450): (75.0, 75.5, 76.0, 75.2, 75.8),
            ("Distinct", 450): (70.0, 70.0, 70.0, 70.0, 70.0),
            ("Looped", 9000): (80.0, 79.9, 80.1, 79.8, 80.2),
            ("Distinct", 9000): (85.0, 85.0, 85.0, 85.0, 85.0),
        }
    )
    partial_verdicts = evaluate_hypotheses(
        partial_pathmnist,
        dataset="pathmnist",
        scarce_sample_size=450,
    )
    assert partial_verdicts["H1"].verdict == "inconclusive"
    assert partial_verdicts["H2"].verdict == "inconclusive"

    one_seed = _build_runs_from_acc_map(
        {
            ("Looped", 450): (80.0,),
            ("Distinct", 450): (70.0,),
            ("Narrow", 450): (60.0,),
            ("Short", 450): (55.0,),
            ("Looped", 89996): (85.0,),
            ("Distinct", 89996): (90.0,),
        },
        seeds=(0,),
    )
    verdicts_one = evaluate_hypotheses(one_seed, dataset="pathmnist")
    assert verdicts_one["H1"].verdict == "inconclusive"
    assert verdicts_one["H2"].verdict == "inconclusive"
    assert verdicts_one["H3"].verdict == "inconclusive"
    assert verdicts_one["H1"].comparisons["delta_scarce_minus_full"] is None
    assert verdicts_one["H2"].comparisons["looped_minus_distinct_full"] is None
    assert verdicts_one["H3"].comparisons["looped_minus_narrow_scarce"] is None


def _populate_full_synthetic_shards(
    tmp_path: Path,
) -> tuple[LocalArtifactStore, LocalArtifactStore]:
    shard_a = LocalArtifactStore(tmp_path / "shard_a")
    shard_b = LocalArtifactStore(tmp_path / "shard_b")
    acc_table: dict[tuple[str, int], tuple[float, ...]] = {
        ("Looped", 450): (75.0, 75.4, 75.8, 75.2, 75.6),
        ("Looped-SpatialUntied", 450): (74.5, 74.9, 75.3, 74.8, 75.1),
        ("Distinct", 450): (70.0, 70.1, 70.0, 69.9, 70.0),
        ("Narrow", 450): (71.0, 71.2, 71.1, 70.9, 71.0),
        ("Short", 450): (69.0, 69.1, 68.9, 69.2, 69.0),
        ("Looped", 89996): (88.0, 88.1, 87.9, 88.2, 87.8),
        ("Looped-SpatialUntied", 89996): (88.4, 88.5, 88.3, 88.6, 88.2),
        ("Distinct", 89996): (90.0, 90.0, 90.1, 89.9, 90.0),
        ("Narrow", 89996): (85.0, 85.1, 84.9, 85.2, 84.8),
        ("Short", 89996): (82.0, 82.2, 81.9, 82.1, 81.8),
    }
    param_map = {
        "Distinct": 3_668_297,
        "Looped": 963_657,
        "Looped-SpatialUntied": 1_027_657,
        "Narrow": 949_417,
        "Short": 963_657,
    }
    flops_map = {
        "Distinct": 1_970_000_000,
        "Looped": 1_970_000_000,
        "Looped-SpatialUntied": 1_970_000_000,
        "Narrow": 510_000_000,
        "Short": 600_000_000,
    }
    for (arm, size), accs in acc_table.items():
        for seed, acc_pct in enumerate(accs):
            target = shard_a if seed in (0, 1, 2) else shard_b
            run = _make_run_result(
                dataset="pathmnist",
                arm=arm,
                sample_size=size,
                seed=seed,
                ema_test_acc=acc_pct / 100.0,
                param_count=param_map[arm],
                flops_per_image=flops_map[arm],
            )
            target.save_metrics(run.run_id, run.to_dict())

    for size in (450, 89996):
        for seed in (0, 1):
            preds_looped, preds_distinct = _make_prediction_pair(
                n11=20,
                n10=10 if size == 450 else 3,
                n01=2 if size == 450 else 11,
                n00=8,
            )
            probe_looped = _make_probe_result(
                arm="Looped",
                sample_size=size,
                seed=seed,
                predictions=tuple(preds_looped),
                stage3_passes=6,
                early_exit_offset=0.05 if size == 89996 else 0.0,
            )
            probe_distinct = _make_probe_result(
                arm="Distinct",
                sample_size=size,
                seed=seed,
                predictions=tuple(preds_distinct),
                stage3_passes=1,
                early_exit_offset=0.08 if size == 89996 else 0.02,
            )
            target = shard_a if seed == 0 else shard_b
            target.save_probe(probe_looped.probe_id, probe_looped.to_dict())
            target.save_probe(probe_distinct.probe_id, probe_distinct.to_dict())

    return shard_a, shard_b


def test_analysis_cli_generates_lightweight_json_and_verified_artifacts(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    shard_a, shard_b = _populate_full_synthetic_shards(tmp_path)
    out_store = LocalArtifactStore(tmp_path / "analysis_out")

    start = time.monotonic()
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        code = analysis_main(
            [
                "--shard-dirs",
                str(shard_a.root),
                str(shard_b.root),
                "--output-dir",
                str(out_store.root),
                "--dataset",
                "pathmnist",
                "--sample-sizes",
                "450,89996",
                "--seeds",
                "0,1,2,3,4",
            ],
            shard_stores=[shard_a, shard_b],
            output_store=out_store,
        )
    elapsed = time.monotonic() - start
    assert code == 0
    assert elapsed < 10.0

    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["hypotheses"]["H1"]["verdict"] == "confirmed"
    assert payload["hypotheses"]["H2"]["verdict"] == "confirmed"
    assert payload["hypotheses"]["H3"]["verdict"] == "confirmed"
    assert payload["merged"]["missing_run_ids"] == []
    assert len(payload["mcnemar_results"]) == 4
    # Raw per-image predictions are omitted from lightweight summary JSON.
    for probe_summary in payload["merged"]["probes"]:
        assert "predictions" not in probe_summary
        expected_count = 40 if probe_summary["sample_size"] == 450 else 42
        assert probe_summary["num_predictions"] == expected_count

    expected_pngs = (
        "sample_size_curves.png",
        "probe_early_exit_and_cosine.png",
        "probe_calibration_curves.png",
        "probe_paired_error_grid.png",
    )
    for name in expected_pngs:
        path = Path(payload["generated_files"][name])
        assert path.is_file()
        raw = path.read_bytes()
        assert raw.startswith(b"\x89PNG\r\n\x1a\n")
        assert len(raw) > 5_000

    with Path(payload["generated_files"]["sample_size_summary.csv"]).open(
        encoding="utf-8", newline=""
    ) as handle:
        summary_rows = list(csv.DictReader(handle))
    assert len(summary_rows) == 10

    with Path(payload["generated_files"]["hypothesis_verdicts.csv"]).open(
        encoding="utf-8", newline=""
    ) as handle:
        verdict_rows = list(csv.DictReader(handle))
    assert [row["hypothesis"] for row in verdict_rows] == ["H1", "H2", "H3"]
    assert all(row["verdict"] == "confirmed" for row in verdict_rows)

    with Path(payload["generated_files"]["mcnemar_summary.csv"]).open(
        encoding="utf-8", newline=""
    ) as handle:
        mcnemar_rows = list(csv.DictReader(handle))
    assert len(mcnemar_rows) == 4

    report_md = Path(payload["generated_files"]["analysis_report.md"]).read_text(encoding="utf-8")
    assert "confirmed" in report_md
    assert "Sample Size" in report_md
    assert "Probe" in report_md
    assert "| Split | Weights |" in report_md
    for forbidden in ("\u2014", "\u2013", "\u2018", "\u2019", "\u201c", "\u201d"):
        assert forbidden not in report_md

    summary_json_path = Path(payload["generated_files"]["analysis_summary.json"])
    summary_json = json.loads(summary_json_path.read_text(encoding="utf-8"))
    assert summary_json["hypotheses"]["H1"]["verdict"] == "confirmed"
    assert summary_json["generated_files"]["analysis_summary.json"] == str(summary_json_path)


def test_single_pass_probes_and_uniform_matrix_render_without_warnings(tmp_path: Path) -> None:
    shard = LocalArtifactStore(tmp_path / "shard")
    preds_a, preds_b = _make_prediction_pair(n11=5, n10=5, n01=5, n00=5)
    for arm, preds in (("Distinct", preds_a), ("Narrow", preds_b)):
        run = _make_run_result(arm=arm, sample_size=450, seed=0, ema_test_acc=0.50)
        shard.save_metrics(run.run_id, run.to_dict())
        probe = _make_probe_result(
            arm=arm,
            sample_size=450,
            seed=0,
            predictions=tuple(preds),
            stage3_passes=1,
        )
        shard.save_probe(probe.probe_id, probe.to_dict())

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        report = run_analysis(
            [shard],
            LocalArtifactStore(tmp_path / "out"),
            AnalysisConfig(
                dataset="pathmnist",
                expected_arms=("Distinct", "Narrow"),
                expected_sample_sizes=(450,),
                expected_seeds=(0,),
            ),
        )
    for png_name in (
        "sample_size_curves.png",
        "probe_early_exit_and_cosine.png",
        "probe_calibration_curves.png",
        "probe_paired_error_grid.png",
    ):
        assert Path(report.generated_files[png_name]).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_run_analysis_metrics_only_and_cli_error_exit_codes(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    shard_a = LocalArtifactStore(tmp_path / "shard_a")
    shard_b = LocalArtifactStore(tmp_path / "shard_b")
    run_a = _make_run_result(arm="Looped", sample_size=450, seed=0, ema_test_acc=0.75)
    run_b = _make_run_result(arm="Distinct", sample_size=450, seed=0, ema_test_acc=0.70)
    shard_a.save_metrics(run_a.run_id, run_a.to_dict())
    shard_b.save_metrics(run_b.run_id, run_b.to_dict())

    report = run_analysis(
        [shard_a, shard_b],
        LocalArtifactStore(tmp_path / "out_metrics_only"),
        AnalysisConfig(
            dataset="pathmnist",
            expected_arms=("Looped", "Distinct"),
            expected_sample_sizes=(450,),
            expected_seeds=(0,),
        ),
    )
    assert "sample_size_curves.png" in report.generated_files
    assert "probe_early_exit_and_cosine.png" not in report.generated_files

    conflict = _make_run_result(arm="Looped", sample_size=450, seed=0, ema_test_acc=0.82)
    shard_b.save_metrics(conflict.run_id, conflict.to_dict())
    fail_code = analysis_main(
        [
            "--shard-dirs",
            str(shard_a.root),
            str(shard_b.root),
            "--output-dir",
            str(tmp_path / "out_fail"),
            "--dataset",
            "pathmnist",
            "--arms",
            "Looped,Distinct",
            "--sample-sizes",
            "450",
            "--seeds",
            "0",
        ]
    )
    assert fail_code == 2
    assert "conflict" in capsys.readouterr().err.lower()

    # Malformed metrics JSON missing required keys exits cleanly with status 2.
    bad_dir = tmp_path / "malformed"
    _write_raw_json(bad_dir / "metrics" / "incomplete.json", {"run_id": "incomplete"})
    bad_code = analysis_main(
        [
            "--shard-dirs",
            str(bad_dir),
            "--output-dir",
            str(tmp_path / "out_bad"),
            "--dataset",
            "pathmnist",
            "--arms",
            "Looped",
            "--sample-sizes",
            "450",
            "--seeds",
            "0",
        ]
    )
    assert bad_code == 2
    assert "invalid metrics JSON" in capsys.readouterr().err
