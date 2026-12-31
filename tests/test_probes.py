"""Seam tests for zero-retraining mechanistic Probes."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
import torch
from torch.utils.data import Dataset, TensorDataset

from looped_convnext import (
    DatasetSplitBundle,
    LocalArtifactStore,
    ProbeConfig,
    ProbeResult,
    ResidualScaleMode,
    RunConfig,
    RunMode,
    SyntheticDatasetAdapter,
    compute_nll_and_ece,
    fit_temperature,
    run_experiment,
    run_probes,
)
from looped_convnext.probe_cli import main as probe_cli_main


def test_local_store_save_and_load_probe_round_trips_and_validates(tmp_path: Path) -> None:
    store = LocalArtifactStore(root=tmp_path)
    payload = {
        "probe_id": "synthetic__Looped__n8__s0__test__ema",
        "target_accuracy": 0.5,
        "consecutive_cosines": [0.25, -0.5],
    }

    store.save_probe("synthetic__Looped__n8__s0__test__ema", payload)

    probe_file = store.probe_path("synthetic__Looped__n8__s0__test__ema")
    assert probe_file == tmp_path / "probes" / "synthetic__Looped__n8__s0__test__ema.json"
    assert probe_file.is_file()
    assert store.load_probe("synthetic__Looped__n8__s0__test__ema") == payload

    for bad_value in (float("nan"), float("inf")):
        with pytest.raises(ValueError, match="Out of range float values"):
            store.save_probe("bad__probe", {"score": bad_value})
        assert not store.probe_path("bad__probe").exists()

    for bad_id in ("", "../escape", "nested/id", r"nested\id", "a..b", ".hidden"):
        with pytest.raises(ValueError, match="probe_id"):
            store.save_probe(bad_id, {"ok": True})


def test_compute_nll_and_ece_matches_hand_computed_literals() -> None:
    logits = torch.tensor(
        [
            [math.log(9.0), 0.0],
            [math.log(9.0), 0.0],
            [0.0, math.log(3.0)],
            [0.0, math.log(3.0)],
        ],
        dtype=torch.float64,
    )
    labels = torch.tensor([0, 1, 1, 1], dtype=torch.long)

    nll_15, ece_15 = compute_nll_and_ece(logits, labels, temperature=1.0, num_bins=15)
    nll_10, ece_10 = compute_nll_and_ece(logits, labels, temperature=1.0, num_bins=10)

    # -ln(0.9 * 0.1 * 0.75 * 0.75) / 4 = -ln(0.050625) / 4
    assert nll_15 == pytest.approx(0.7458274383888585, abs=1e-9)
    assert ece_15 == pytest.approx(0.325, abs=1e-9)
    assert nll_10 == pytest.approx(0.7458274383888585, abs=1e-9)
    assert ece_10 == pytest.approx(0.325, abs=1e-9)

    with pytest.raises(ValueError, match="temperature"):
        compute_nll_and_ece(logits, labels, temperature=0.0)
    with pytest.raises(ValueError, match="num_bins"):
        compute_nll_and_ece(logits, labels, num_bins=0)
    for bad_scalar in (float("nan"), float("inf")):
        bad_logits = logits.clone()
        bad_logits[0, 0] = bad_scalar
        with pytest.raises(ValueError, match="finite"):
            compute_nll_and_ece(bad_logits, labels)


def test_fit_temperature_matches_analytical_optimum_and_handles_edge_cases() -> None:
    margin = 2.0 * math.log(3.0)
    logits = torch.tensor(
        [[margin, 0.0], [margin, 0.0], [margin, 0.0], [margin, 0.0]],
        dtype=torch.float64,
    )
    labels = torch.tensor([0, 0, 0, 1], dtype=torch.long)

    nll_before, ece_before = compute_nll_and_ece(logits, labels, temperature=1.0, num_bins=15)
    fitted_t = fit_temperature(logits, labels)
    nll_after, ece_after = compute_nll_and_ece(logits, labels, temperature=fitted_t, num_bins=15)

    # -(3 * ln(0.9) + ln(0.1)) / 4 and -(3 * ln(0.75) + ln(0.25)) / 4
    assert nll_before == pytest.approx(0.6546666599918811, abs=1e-9)
    assert ece_before == pytest.approx(0.15, abs=1e-9)
    assert fitted_t == pytest.approx(2.0, abs=1e-6)
    assert nll_after == pytest.approx(0.5623351446188083, abs=1e-9)
    assert ece_after == pytest.approx(0.0, abs=1e-6)

    for bad_scalar in (float("nan"), float("inf")):
        bad_logits = logits.clone()
        bad_logits[1, 1] = bad_scalar
        with pytest.raises(ValueError, match="finite"):
            fit_temperature(bad_logits, labels)

    # Constant zero logits return 1.0 cleanly.
    zero_logits = torch.zeros(4, 3, dtype=torch.float64)
    zero_labels = torch.tensor([0, 1, 2, 0], dtype=torch.long)
    assert fit_temperature(zero_logits, zero_labels) == 1.0

    # Perfectly separable logits stay bounded and do not increase NLL.
    sep_logits = torch.tensor([[2.0, 0.0], [0.0, 2.0], [2.0, 0.0]], dtype=torch.float64)
    sep_labels = torch.tensor([0, 1, 0], dtype=torch.long)
    sep_t = fit_temperature(sep_logits, sep_labels)
    sep_before, _ = compute_nll_and_ece(sep_logits, sep_labels, temperature=1.0)
    sep_after, _ = compute_nll_and_ece(sep_logits, sep_labels, temperature=sep_t)
    assert math.isfinite(sep_t) and 0.05 <= sep_t <= 50.0
    assert sep_after <= sep_before + 1e-12

    # Completely wrong logits stay bounded and do not increase NLL.
    inv_logits = torch.tensor([[2.0, 0.0], [0.0, 2.0], [2.0, 0.0]], dtype=torch.float64)
    inv_labels = torch.tensor([1, 0, 1], dtype=torch.long)
    inv_t = fit_temperature(inv_logits, inv_labels)
    inv_before, _ = compute_nll_and_ece(inv_logits, inv_labels, temperature=1.0)
    inv_after, _ = compute_nll_and_ece(inv_logits, inv_labels, temperature=inv_t)
    assert math.isfinite(inv_t) and 0.05 <= inv_t <= 50.0
    assert inv_after <= inv_before + 1e-12


class _ExplodingTestDataset(Dataset[Any]):
    def __len__(self) -> int:
        raise AssertionError("Validation-split Probe must never inspect bundle.test")

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        raise AssertionError("Validation-split Probe must never read bundle.test")


class _FixedBundleAdapter:
    def __init__(self, bundle: DatasetSplitBundle) -> None:
        self._bundle = bundle

    def load_splits(
        self,
        *,
        sample_size: int,
        seed: int,
        mode: RunMode,
    ) -> DatasetSplitBundle:
        return self._bundle


def _snapshot_checkpoint(checkpoint: dict[str, Any]) -> dict[str, dict[str, torch.Tensor]]:
    return {
        key: {name: tensor.clone() for name, tensor in checkpoint[key].items()}
        for key in ("model_state_dict", "ema_state_dict")
    }


@pytest.mark.parametrize(
    ("arm", "residual_scale", "expected_passes", "expected_mult", "expected_untied"),
    [
        ("Distinct", "1.0", 1, 1.0, False),
        ("Looped", "1.0", 6, 1.0, False),
        ("Looped", "1/R", 6, 1.0 / 6.0, False),
        ("Looped-SpatialUntied", "1.0", 6, 1.0, True),
        ("Looped-SpatialUntied", "1/R", 6, 1.0 / 6.0, True),
        ("Narrow", "1.0", 1, 1.0, False),
        ("Short", "1.0", 1, 1.0, False),
    ],
)
def test_run_probes_all_five_arms_and_residual_scales(
    tmp_path: Path,
    arm: str,
    residual_scale: ResidualScaleMode,
    expected_passes: int,
    expected_mult: float,
    expected_untied: bool,
) -> None:
    run_cfg = RunConfig(
        dataset="synthetic",
        arm=arm,
        sample_size=8,
        seed=0,
        steps=2,
        batch_size=4,
        image_size=32,
        num_classes=9,
        lr=1e-3,
        warmup_steps=1,
        mode="sweep",
        precision="auto",
        residual_scale=residual_scale,
        device="cpu",
    )
    adapter = SyntheticDatasetAdapter(
        image_size=32,
        num_classes=9,
        train_pool_size=16,
        val_size=6,
        test_size=6,
    )
    store = LocalArtifactStore(root=tmp_path)
    run_result = run_experiment(run_cfg, adapter, store)

    before_ckpt = _snapshot_checkpoint(store.load_checkpoint(run_result.run_id))

    probe_cfg = ProbeConfig(
        run_id=run_result.run_id,
        target_split="test",
        batch_size=4,
        device="cpu",
    )
    result = run_probes(probe_cfg, adapter, store)

    # AC1: weights remain unchanged after zero-retraining Probes.
    after_ckpt = store.load_checkpoint(run_result.run_id)
    for section in ("model_state_dict", "ema_state_dict"):
        assert set(after_ckpt[section]) == set(before_ckpt[section])
        for name, tensor in before_ckpt[section].items():
            assert torch.equal(after_ckpt[section][name], tensor)

    assert result.run_id == run_result.run_id
    assert result.arm == arm
    assert result.residual_scale == residual_scale
    assert result.stage3_passes == expected_passes
    assert result.stage3_residual_multiplier == pytest.approx(expected_mult)
    assert run_result.ema_test_acc is not None
    assert run_result.ema_test_loss is not None
    assert result.target_accuracy == pytest.approx(run_result.ema_test_acc)
    assert result.target_loss == pytest.approx(run_result.ema_test_loss, abs=1e-5)

    # AC2: early exit, consecutive cosines, residual norms, and straightness.
    traj = result.trajectory
    assert traj.stage3_passes == expected_passes
    assert [entry.pass_number for entry in traj.early_exit] == list(range(1, expected_passes + 1))
    assert traj.early_exit[-1].accuracy == pytest.approx(run_result.ema_test_acc)
    assert traj.early_exit[-1].loss == pytest.approx(run_result.ema_test_loss, abs=1e-5)
    assert len(traj.residual_norms) == expected_passes
    assert all(math.isfinite(norm) and norm >= 0.0 for norm in traj.residual_norms)
    assert math.isfinite(traj.straightness) and 0.0 <= traj.straightness <= 1.0

    if expected_passes > 1:
        assert len(traj.consecutive_cosines) == expected_passes - 1
        assert all(
            math.isfinite(cos) and -1.0 <= cos <= 1.0 for cos in traj.consecutive_cosines
        )

        # AC3: test-time extra Passes and fixed-horizon Euler 1/R refinement.
        expected_extra_policy = "clamp_last" if expected_untied else "shared"
        expected_euler_policy = "piecewise_horizon" if expected_untied else "shared"
        assert [p.passes for p in result.extra_pass_curve] == [6, 8, 10, 12]
        for point in result.extra_pass_curve:
            assert point.spatial_policy == expected_extra_policy
            assert point.residual_multiplier == pytest.approx(expected_mult)
            assert math.isfinite(point.loss) and point.loss >= 0.0
            assert 0.0 <= point.accuracy <= 1.0
        assert result.extra_pass_curve[0].accuracy == pytest.approx(run_result.ema_test_acc)
        assert result.extra_pass_curve[0].loss == pytest.approx(run_result.ema_test_loss, abs=1e-5)

        expected_horizon = 6.0 if residual_scale == "1.0" else 1.0
        assert [p.passes for p in result.euler_refinement_curve] == [6, 12, 24]
        for point in result.euler_refinement_curve:
            assert point.spatial_policy == expected_euler_policy
            assert point.passes * point.residual_multiplier == pytest.approx(expected_horizon)
            assert math.isfinite(point.loss) and point.loss >= 0.0
            assert 0.0 <= point.accuracy <= 1.0
        assert result.euler_refinement_curve[0].accuracy == pytest.approx(run_result.ema_test_acc)
        assert result.euler_refinement_curve[0].loss == pytest.approx(
            run_result.ema_test_loss,
            abs=1e-5,
        )
    else:
        assert traj.consecutive_cosines == ()
        assert traj.straightness == pytest.approx(1.0)
        assert result.extra_pass_curve == ()
        assert result.euler_refinement_curve == ()

    # AC4: validation-only temperature calibration.
    cal = result.calibration
    assert math.isfinite(cal.fitted_temperature) and cal.fitted_temperature > 0.0
    assert cal.num_bins == 15
    assert cal.val_nll_after <= cal.val_nll_before + 1e-12
    assert cal.val_nll_before == pytest.approx(run_result.ema_val_loss, abs=1e-5)
    assert cal.target_nll_before == pytest.approx(run_result.ema_test_loss, abs=1e-5)
    for ece in (
        cal.val_ece_before,
        cal.val_ece_after,
        cal.target_ece_before,
        cal.target_ece_after,
    ):
        assert math.isfinite(ece) and 0.0 <= ece <= 1.0

    # AC5: per-image prediction export schema.
    assert len(result.predictions) == 6
    assert [p.index for p in result.predictions] == [0, 1, 2, 3, 4, 5]
    correct = 0
    for pred in result.predictions:
        assert 0 <= pred.true_label < 9
        assert 0 <= pred.predicted_label < 9
        assert 0.0 <= pred.calibrated_confidence <= 1.0
        if pred.predicted_label == pred.true_label:
            correct += 1
    assert correct / 6.0 == pytest.approx(run_result.ema_test_acc)

    # AC6: persistence round-trip through ArtifactStore.
    assert store.probe_path(result.probe_id).is_file()
    raw_payload = store.load_probe(result.probe_id)
    for row in raw_payload["predictions"]:
        assert set(row.keys()) == {
            "index",
            "true_label",
            "predicted_label",
            "calibrated_confidence",
        }
    assert ProbeResult.from_dict(raw_payload) == result


def test_run_probes_constant_increment_matches_hand_derived_trajectory_literals(
    tmp_path: Path,
) -> None:
    run_cfg = RunConfig(
        dataset="synthetic",
        arm="Looped",
        sample_size=8,
        seed=0,
        steps=1,
        batch_size=4,
        image_size=32,
        num_classes=9,
        mode="sweep",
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
    run_result = run_experiment(run_cfg, adapter, store)

    checkpoint = store.load_checkpoint(run_result.run_id)
    for section in ("model_state_dict", "ema_state_dict"):
        checkpoint[section]["stages.2.blocks.0.pwconv2.weight"].zero_()
        bias = checkpoint[section]["stages.2.blocks.0.pwconv2.bias"]
        bias.zero_()
        bias[0] = 3.0
        bias[1] = 4.0
    store.save_checkpoint(run_result.run_id, checkpoint)

    result = run_probes(
        ProbeConfig(run_id=run_result.run_id, target_split="test", batch_size=4),
        adapter,
        store,
    )

    # Stage 3 on 32x32 input is 8x8 -> sqrt(64 * (3^2 + 4^2)) = 8 * 5 = 40.0 per Pass.
    assert result.trajectory.residual_norms == pytest.approx(
        (40.0, 40.0, 40.0, 40.0, 40.0, 40.0),
        abs=1e-5,
    )
    assert result.trajectory.consecutive_cosines == pytest.approx(
        (1.0, 1.0, 1.0, 1.0, 1.0),
        abs=1e-6,
    )
    assert result.trajectory.straightness == pytest.approx(1.0, abs=1e-6)


def test_run_probes_spatial_untied_alternating_trajectory_and_euler_piecewise_horizon(
    tmp_path: Path,
) -> None:
    run_cfg = RunConfig(
        dataset="synthetic",
        arm="Looped-SpatialUntied",
        sample_size=8,
        seed=0,
        steps=1,
        batch_size=4,
        image_size=32,
        num_classes=9,
        mode="sweep",
        residual_scale="1.0",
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
    run_result = run_experiment(run_cfg, adapter, store)

    checkpoint = store.load_checkpoint(run_result.run_id)
    signs = (1.0, 1.0, 1.0, 1.0, -1.0, -1.0)
    norm_scale = math.sqrt(1.0 / 128.0)

    for section in ("model_state_dict", "ema_state_dict"):
        state = checkpoint[section]
        for key, tensor in state.items():
            if not key.startswith("stages.2.") and not key.startswith("head"):
                tensor.zero_()
        state["stages.2.blocks.0.norm.weight"].fill_(1.0)
        state["stages.2.blocks.0.norm.bias"].zero_()
        state["stages.2.blocks.0.grn.gamma"].zero_()
        state["stages.2.blocks.0.grn.beta"].zero_()
        pw1_w = state["stages.2.blocks.0.pwconv1.weight"]
        pw1_w.zero_()
        pw1_w[0, 0] = norm_scale
        pw1_w[1, 1] = norm_scale
        state["stages.2.blocks.0.pwconv1.bias"].zero_()
        pw2_w = state["stages.2.blocks.0.pwconv2.weight"]
        pw2_w.zero_()
        pw2_w[0, 0] = 1.0
        pw2_w[0, 1] = -1.0
        state["stages.2.blocks.0.pwconv2.bias"].zero_()
        for pass_idx, sign in enumerate(signs):
            state[f"stages.2.blocks.0.dwconvs.{pass_idx}.weight"].zero_()
            bias = state[f"stages.2.blocks.0.dwconvs.{pass_idx}.bias"]
            bias.zero_()
            bias[0] = sign
            bias[1] = -sign
        state["head_norm.weight"].fill_(1.0)
        state["head_norm.bias"].zero_()
        state["head.weight"].zero_()
        state["head.weight"][0, 0] = 1.0
        state["head.bias"].zero_()

    store.save_checkpoint(run_result.run_id, checkpoint)

    result = run_probes(
        ProbeConfig(
            run_id=run_result.run_id,
            target_split="test",
            batch_size=4,
            extra_pass_counts=(6, 12),
            euler_pass_counts=(6, 12, 24),
        ),
        adapter,
        store,
    )

    # GELU(s) - GELU(-s) = s -> delta_t = [s_t, 0, ...] on 8x8 -> ||delta_t||_2 = 8.0.
    assert result.trajectory.residual_norms == pytest.approx(
        (8.0, 8.0, 8.0, 8.0, 8.0, 8.0),
        abs=1e-2,
    )
    assert result.trajectory.consecutive_cosines == pytest.approx(
        (1.0, 1.0, 1.0, -1.0, 1.0),
        abs=1e-5,
    )
    # 4 steps +1 and 2 steps -1 -> net displacement 2, path length 6 -> straightness = 1/3.
    assert result.trajectory.straightness == pytest.approx(1.0 / 3.0, abs=1e-5)

    # Fixed-horizon Euler with piecewise_horizon integrates each filter for H/6 identically.
    assert [p.spatial_policy for p in result.euler_refinement_curve] == [
        "piecewise_horizon",
        "piecewise_horizon",
        "piecewise_horizon",
    ]
    base_loss = result.euler_refinement_curve[0].loss
    assert result.euler_refinement_curve[1].loss == pytest.approx(base_loss, abs=1e-4)
    assert result.euler_refinement_curve[2].loss == pytest.approx(base_loss, abs=1e-4)

    # Extra Passes with clamp_last repeat the final -1 filter and flip the state sign.
    assert [p.spatial_policy for p in result.extra_pass_curve] == ["clamp_last", "clamp_last"]
    assert abs(result.extra_pass_curve[1].loss - base_loss) > 1.0


def test_run_probes_pathmnist_geometry_64x64_ema_and_online(tmp_path: Path) -> None:
    run_cfg = RunConfig(
        dataset="synthetic",
        arm="Looped",
        sample_size=8,
        seed=2,
        steps=2,
        batch_size=4,
        image_size=64,
        num_classes=9,
        lr=1e-2,
        warmup_steps=1,
        ema_decay=0.5,
        mode="sweep",
        device="cpu",
    )
    adapter = SyntheticDatasetAdapter(
        image_size=64,
        num_classes=9,
        train_pool_size=16,
        val_size=4,
        test_size=4,
    )
    store = LocalArtifactStore(root=tmp_path)
    run_result = run_experiment(run_cfg, adapter, store)

    ema_res = run_probes(
        ProbeConfig(run_id=run_result.run_id, target_split="test", use_ema=True, batch_size=4),
        adapter,
        store,
    )
    online_res = run_probes(
        ProbeConfig(run_id=run_result.run_id, target_split="test", use_ema=False, batch_size=4),
        adapter,
        store,
    )

    assert ema_res.probe_id == f"{run_result.run_id}__test__ema"
    assert online_res.probe_id == f"{run_result.run_id}__test__online"
    assert ema_res.use_ema is True
    assert online_res.use_ema is False
    assert ema_res.target_loss != pytest.approx(online_res.target_loss)
    assert store.probe_path(ema_res.probe_id).is_file()
    assert store.probe_path(online_res.probe_id).is_file()


def test_temperature_scaling_ignores_target_split_perturbations(tmp_path: Path) -> None:
    run_cfg = RunConfig(
        dataset="synthetic",
        arm="Looped",
        sample_size=8,
        seed=1,
        steps=2,
        batch_size=4,
        image_size=32,
        num_classes=9,
        mode="sweep",
        device="cpu",
    )
    base_adapter = SyntheticDatasetAdapter(
        image_size=32,
        num_classes=9,
        train_pool_size=16,
        val_size=8,
        test_size=8,
    )
    store = LocalArtifactStore(root=tmp_path)
    run_result = run_experiment(run_cfg, base_adapter, store)

    bundle_a = base_adapter.load_splits(sample_size=8, seed=1, mode="sweep")
    assert isinstance(bundle_a.test, TensorDataset)
    test_images, test_labels = bundle_a.test.tensors
    perturbed_test = TensorDataset(test_images * 5.0 + 3.0, (test_labels + 1) % 9)
    bundle_b = DatasetSplitBundle(
        train=bundle_a.train,
        val=bundle_a.val,
        test=perturbed_test,
        num_classes=bundle_a.num_classes,
        image_size=bundle_a.image_size,
    )

    res_a = run_probes(
        ProbeConfig(
            run_id=run_result.run_id,
            target_split="test",
            batch_size=4,
            probe_id="iso__a",
        ),
        _FixedBundleAdapter(bundle_a),
        store,
    )
    res_b = run_probes(
        ProbeConfig(
            run_id=run_result.run_id,
            target_split="test",
            batch_size=4,
            probe_id="iso__b",
        ),
        _FixedBundleAdapter(bundle_b),
        store,
    )

    assert res_a.calibration.fitted_temperature == res_b.calibration.fitted_temperature
    assert res_a.calibration.val_nll_before == res_b.calibration.val_nll_before
    assert res_a.calibration.val_nll_after == res_b.calibration.val_nll_after
    assert res_a.calibration.val_ece_before == res_b.calibration.val_ece_before
    assert res_a.calibration.val_ece_after == res_b.calibration.val_ece_after
    assert res_a.calibration.target_nll_after != res_b.calibration.target_nll_after


def test_run_probes_enforces_pilot_test_lockout_and_allows_val_split(tmp_path: Path) -> None:
    run_cfg = RunConfig(
        dataset="synthetic",
        arm="Looped",
        sample_size=8,
        seed=0,
        steps=2,
        batch_size=4,
        image_size=32,
        num_classes=9,
        mode="pilot",
        device="cpu",
    )
    base_adapter = SyntheticDatasetAdapter(
        image_size=32,
        num_classes=9,
        train_pool_size=16,
        val_size=6,
        test_size=6,
    )
    pilot_bundle = base_adapter.load_splits(sample_size=8, seed=0, mode="pilot")
    guarded_adapter = _FixedBundleAdapter(
        DatasetSplitBundle(
            train=pilot_bundle.train,
            val=pilot_bundle.val,
            test=_ExplodingTestDataset(),
            num_classes=pilot_bundle.num_classes,
            image_size=pilot_bundle.image_size,
        )
    )
    store = LocalArtifactStore(root=tmp_path)
    run_result = run_experiment(run_cfg, guarded_adapter, store)

    with pytest.raises(ValueError, match="Pilot"):
        run_probes(
            ProbeConfig(run_id=run_result.run_id, target_split="test", batch_size=4),
            guarded_adapter,
            store,
        )

    probe_result = run_probes(
        ProbeConfig(run_id=run_result.run_id, target_split="val", batch_size=4),
        guarded_adapter,
        store,
    )

    assert probe_result.target_split == "val"
    assert probe_result.calibration.val_nll_before == pytest.approx(
        run_result.ema_val_loss,
        abs=1e-5,
    )
    assert probe_result.calibration.target_nll_before == pytest.approx(
        run_result.ema_val_loss,
        abs=1e-5,
    )


def test_run_probes_handles_zero_increment_stage3_trajectory(tmp_path: Path) -> None:
    run_cfg = RunConfig(
        dataset="synthetic",
        arm="Looped",
        sample_size=8,
        seed=0,
        steps=1,
        batch_size=4,
        image_size=32,
        num_classes=9,
        mode="sweep",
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
    run_result = run_experiment(run_cfg, adapter, store)

    checkpoint = store.load_checkpoint(run_result.run_id)
    for section in ("model_state_dict", "ema_state_dict"):
        checkpoint[section]["stages.2.blocks.0.pwconv2.weight"].zero_()
        checkpoint[section]["stages.2.blocks.0.pwconv2.bias"].zero_()
    store.save_checkpoint(run_result.run_id, checkpoint)

    probe_result = run_probes(
        ProbeConfig(run_id=run_result.run_id, target_split="test", batch_size=4),
        adapter,
        store,
    )

    assert probe_result.trajectory.consecutive_cosines == (0.0, 0.0, 0.0, 0.0, 0.0)
    assert probe_result.trajectory.residual_norms == (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    assert probe_result.trajectory.straightness == 0.0


def test_probe_cli_runs_end_to_end_and_defaults_pilot_to_val(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    adapter = SyntheticDatasetAdapter(
        image_size=32,
        num_classes=9,
        train_pool_size=32,
        val_size=4,
        test_size=4,
    )
    store = LocalArtifactStore(root=tmp_path)
    sweep_result = run_experiment(
        RunConfig(
            dataset="synthetic",
            arm="Looped",
            sample_size=8,
            seed=4,
            steps=2,
            batch_size=4,
            image_size=32,
            num_classes=9,
            mode="sweep",
            device="cpu",
        ),
        adapter,
        store,
    )

    exit_ema = probe_cli_main(
        [
            "--run-id",
            sweep_result.run_id,
            "--output-dir",
            str(tmp_path),
            "--dataset",
            "synthetic",
            "--extra-passes",
            "6,8",
            "--euler-passes",
            "6,12",
            "--batch-size",
            "4",
            "--device",
            "cpu",
            "--use-ema",
        ]
    )
    assert exit_ema == 0
    ema_stdout = json.loads(capsys.readouterr().out)
    ema_probe_id = f"{sweep_result.run_id}__test__ema"
    assert ema_stdout == store.load_probe(ema_probe_id)
    assert ema_stdout["use_ema"] is True
    assert ema_stdout["target_split"] == "test"
    assert [p["passes"] for p in ema_stdout["extra_pass_curve"]] == [6, 8]
    assert [p["passes"] for p in ema_stdout["euler_refinement_curve"]] == [6, 12]

    pilot_result = run_experiment(
        RunConfig(
            dataset="synthetic",
            arm="Short",
            sample_size=8,
            seed=1,
            steps=1,
            batch_size=4,
            image_size=32,
            num_classes=9,
            mode="pilot",
            device="cpu",
        ),
        adapter,
        store,
    )
    exit_pilot = probe_cli_main(
        [
            "--run-id",
            pilot_result.run_id,
            "--output-dir",
            str(tmp_path),
            "--batch-size",
            "4",
            "--no-use-ema",
        ]
    )
    assert exit_pilot == 0
    pilot_stdout = json.loads(capsys.readouterr().out)
    assert pilot_stdout["target_split"] == "val"
    assert pilot_stdout["use_ema"] is False


def test_probe_cli_rejects_dataset_mismatch_and_invalid_arguments(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    adapter = SyntheticDatasetAdapter(
        image_size=32,
        num_classes=9,
        train_pool_size=32,
        val_size=4,
        test_size=4,
    )
    store = LocalArtifactStore(root=tmp_path)
    run_result = run_experiment(
        RunConfig(
            dataset="synthetic",
            arm="Short",
            sample_size=8,
            seed=0,
            steps=1,
            batch_size=4,
            image_size=32,
            num_classes=9,
            mode="sweep",
            device="cpu",
        ),
        adapter,
        store,
    )

    exit_mismatch = probe_cli_main(
        [
            "--run-id",
            run_result.run_id,
            "--output-dir",
            str(tmp_path),
            "--dataset",
            "pathmnist",
        ]
    )
    assert exit_mismatch == 2
    assert "does not match checkpoint dataset" in capsys.readouterr().err

    exit_bad_pass = probe_cli_main(
        [
            "--run-id",
            run_result.run_id,
            "--output-dir",
            str(tmp_path),
            "--dataset",
            "synthetic",
            "--extra-passes",
            "0",
        ]
    )
    assert exit_bad_pass == 2
    assert "extra-passes" in capsys.readouterr().err

    exit_non_int = probe_cli_main(
        [
            "--run-id",
            run_result.run_id,
            "--output-dir",
            str(tmp_path),
            "--dataset",
            "synthetic",
            "--euler-passes",
            "abc",
        ]
    )
    assert exit_non_int == 2
    assert "euler-passes" in capsys.readouterr().err
