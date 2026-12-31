"""Seam tests for the Experiment Runner interface."""

from pathlib import Path
from typing import Any

import pytest
import torch
from torch.utils.data import Dataset

from looped_convnext import (
    DatasetSplitBundle,
    LocalArtifactStore,
    RunConfig,
    RunMode,
    RunResult,
    SyntheticDatasetAdapter,
    build_model,
    resolve_precision_policy,
    run_experiment,
)
from looped_convnext.cli import main as cli_main
from looped_convnext.models.convnext_v2 import GlobalResponseNorm
from looped_convnext.runner import adamw_parameter_groups


def test_distinct_two_step_run_persists_reloadable_metrics_and_checkpoint(tmp_path: Path) -> None:
    config = RunConfig(
        dataset="synthetic",
        arm="Distinct",
        sample_size=16,
        seed=0,
        steps=2,
        batch_size=4,
        image_size=64,
        num_classes=9,
        lr=1e-3,
        warmup_steps=1,
        mode="sweep",
        precision="auto",
        device="cpu",
    )
    dataset_adapter = SyntheticDatasetAdapter(
        image_size=64,
        num_classes=9,
        train_pool_size=32,
        val_size=8,
        test_size=8,
    )
    store = LocalArtifactStore(root=tmp_path)

    result = run_experiment(config, dataset_adapter, store)

    assert result.run_id == "synthetic__Distinct__n16__s0"
    assert result.param_count == 3_668_297
    assert result.flops_per_image == 1_971_982_848
    assert result.resolved_precision == "fp32"
    assert result.use_grad_scaler is False
    assert result.steps_completed == 2
    assert result.final_train_loss >= 0.0
    assert torch.isfinite(torch.tensor(result.final_train_loss))
    assert torch.isfinite(torch.tensor(result.val_loss))
    assert torch.isfinite(torch.tensor(result.ema_val_loss))
    assert 0.0 <= result.val_acc <= 1.0
    assert 0.0 <= result.ema_val_acc <= 1.0
    assert result.test_acc is not None and 0.0 <= result.test_acc <= 1.0
    assert result.ema_test_acc is not None and 0.0 <= result.ema_test_acc <= 1.0

    reloaded = RunResult.from_dict(store.load_metrics(result.run_id))
    assert reloaded == result

    checkpoint = store.load_checkpoint(result.run_id)
    reloaded_config = RunConfig(**checkpoint["config"])
    assert reloaded_config == config
    restored_model = build_model(reloaded_config.arm, num_classes=reloaded_config.num_classes)
    restored_model.load_state_dict(checkpoint["model_state_dict"])
    restored_ema = build_model(reloaded_config.arm, num_classes=reloaded_config.num_classes)
    restored_ema.load_state_dict(checkpoint["ema_state_dict"])


def test_fixed_steps_cycle_small_sample_deterministically_with_ema(tmp_path: Path) -> None:
    config = RunConfig(
        dataset="synthetic",
        arm="Distinct",
        sample_size=10,
        seed=7,
        steps=6,
        batch_size=4,
        image_size=32,
        num_classes=9,
        lr=1e-2,
        warmup_steps=2,
        ema_decay=0.5,
        mode="sweep",
        precision="auto",
        device="cpu",
    )
    adapter = SyntheticDatasetAdapter(
        image_size=32,
        num_classes=9,
        train_pool_size=20,
        val_size=6,
        test_size=6,
    )
    store_a = LocalArtifactStore(root=tmp_path / "a")
    store_b = LocalArtifactStore(root=tmp_path / "b")

    res_a = run_experiment(config, adapter, store_a)
    res_b = run_experiment(config, adapter, store_b)

    assert res_a.steps_completed == 6
    assert res_a.final_train_loss == res_b.final_train_loss
    assert res_a.val_loss == res_b.val_loss
    assert res_a.ema_val_loss == res_b.ema_val_loss
    assert res_a.test_acc == res_b.test_acc

    ckpt_a = store_a.load_checkpoint(res_a.run_id)
    ckpt_b = store_b.load_checkpoint(res_b.run_id)
    online_w = ckpt_a["model_state_dict"]["head.weight"]
    ema_w = ckpt_a["ema_state_dict"]["head.weight"]
    assert torch.equal(online_w, ckpt_b["model_state_dict"]["head.weight"])
    assert torch.equal(ema_w, ckpt_b["ema_state_dict"]["head.weight"])
    assert not torch.allclose(online_w, ema_w)


def test_default_warmup_is_five_percent_of_steps() -> None:
    config = RunConfig(
        dataset="pathmnist",
        arm="Distinct",
        sample_size=450,
        seed=0,
        steps=6000,
        batch_size=128,
        image_size=64,
        num_classes=9,
    )
    assert config.effective_warmup_steps == 300


def test_precision_policy_auto_and_overrides() -> None:
    cpu_auto = resolve_precision_policy("auto", "cpu")
    assert cpu_auto.resolved_precision == "fp32"
    assert cpu_auto.use_grad_scaler is False

    cpu_fp32 = resolve_precision_policy("fp32", "cpu")
    assert cpu_fp32.resolved_precision == "fp32"
    assert cpu_fp32.use_grad_scaler is False

    t4_auto = resolve_precision_policy("auto", "cuda", bf16_supported=False)
    assert t4_auto.resolved_precision == "fp16"
    assert t4_auto.use_grad_scaler is True

    l4_auto = resolve_precision_policy("auto", "cuda", bf16_supported=True)
    assert l4_auto.resolved_precision == "bf16"
    assert l4_auto.use_grad_scaler is False

    cuda_fp32 = resolve_precision_policy("fp32", "cuda", bf16_supported=False)
    assert cuda_fp32.resolved_precision == "fp32"
    assert cuda_fp32.use_grad_scaler is False

    cuda_fp16 = resolve_precision_policy("fp16", "cuda", bf16_supported=True)
    assert cuda_fp16.resolved_precision == "fp16"
    assert cuda_fp16.use_grad_scaler is True

    cuda_bf16 = resolve_precision_policy("bf16", "cuda", bf16_supported=True)
    assert cuda_bf16.resolved_precision == "bf16"
    assert cuda_bf16.use_grad_scaler is False

    with pytest.raises(ValueError, match="CPU"):
        resolve_precision_policy("fp16", "cpu")
    with pytest.raises(ValueError, match="CPU"):
        resolve_precision_policy("bf16", "cpu")
    with pytest.raises(ValueError, match="bf16"):
        resolve_precision_policy("bf16", "cuda", bf16_supported=False)
    with pytest.raises(ValueError, match="unsupported precision"):
        resolve_precision_policy("fp8", "cuda")  # type: ignore[arg-type]


class _ExplodingTestDataset(Dataset[Any]):
    def __len__(self) -> int:
        raise AssertionError("Pilot mode must never inspect bundle.test")

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        raise AssertionError("Pilot mode must never read bundle.test")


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


def test_pilot_mode_refuses_to_evaluate_supplied_test_split(tmp_path: Path) -> None:
    base = SyntheticDatasetAdapter(
        image_size=32,
        num_classes=10,
        train_pool_size=16,
        val_size=6,
        test_size=6,
    ).load_splits(sample_size=8, seed=1, mode="pilot")
    adapter = _FixedBundleAdapter(
        DatasetSplitBundle(
            train=base.train,
            val=base.val,
            test=_ExplodingTestDataset(),
            num_classes=10,
            image_size=32,
        )
    )
    config = RunConfig(
        dataset="synthetic",
        arm="Distinct",
        sample_size=8,
        seed=1,
        steps=2,
        batch_size=4,
        image_size=32,
        num_classes=10,
        mode="pilot",
        device="cpu",
    )
    store = LocalArtifactStore(root=tmp_path)

    result = run_experiment(config, adapter, store)

    assert result.mode == "pilot"
    assert result.param_count == 3_668_554
    assert result.flops_per_image == 492_999_680
    assert result.test_loss is None
    assert result.test_acc is None
    assert result.ema_test_loss is None
    assert result.ema_test_acc is None


def test_sweep_mode_rejects_missing_test_split_and_metadata_mismatch(tmp_path: Path) -> None:
    store = LocalArtifactStore(root=tmp_path)
    pilot_bundle = SyntheticDatasetAdapter(
        image_size=32,
        num_classes=10,
        train_pool_size=16,
        val_size=6,
        test_size=6,
    ).load_splits(sample_size=8, seed=1, mode="pilot")
    config = RunConfig(
        dataset="synthetic",
        arm="Distinct",
        sample_size=8,
        seed=1,
        steps=1,
        batch_size=4,
        image_size=32,
        num_classes=10,
        mode="sweep",
        device="cpu",
    )
    with pytest.raises(ValueError, match="test split"):
        run_experiment(config, _FixedBundleAdapter(pilot_bundle), store)

    mismatch_adapter = SyntheticDatasetAdapter(
        image_size=64,
        num_classes=9,
        train_pool_size=16,
        val_size=6,
        test_size=6,
    )
    with pytest.raises(ValueError, match="num_classes"):
        run_experiment(config, mismatch_adapter, store)

    size_mismatch_adapter = SyntheticDatasetAdapter(
        image_size=64,
        num_classes=10,
        train_pool_size=16,
        val_size=6,
        test_size=6,
    )
    with pytest.raises(ValueError, match="image_size"):
        run_experiment(config, size_mismatch_adapter, store)


def test_unregistered_arm_raises_through_runner_seam(tmp_path: Path) -> None:
    config = RunConfig(
        dataset="synthetic",
        arm="NoSuchArm",
        sample_size=8,
        seed=0,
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
    with pytest.raises(ValueError, match="Unknown Arm"):
        run_experiment(config, adapter, LocalArtifactStore(root=tmp_path))


def test_adamw_parameter_groups_match_expected_distinct_literals() -> None:
    model = build_model("Distinct", num_classes=9)
    groups = adamw_parameter_groups(model, weight_decay=0.05)
    assert len(groups) == 2
    assert groups[0]["weight_decay"] == 0.05
    assert groups[1]["weight_decay"] == 0.0
    # Independent hand count for Mid-3stage Distinct (10 ConvNeXtV2Blocks):
    # decay: 1 stem + 2 transitions + 10*(dw+pw1+pw2) + 1 head = 34 weight tensors.
    # no_decay: 34 biases + 2*(stem+2 transitions+head_norm+10*norm) + 20 GRN (gamma,beta) = 82.
    assert len(groups[0]["params"]) == 34
    assert len(groups[1]["params"]) == 82

    params_by_name = dict(model.named_parameters())
    no_decay_ids = {id(p) for p in groups[1]["params"]}
    decay_ids = {id(p) for p in groups[0]["params"]}
    assert id(params_by_name["stem.0.weight"]) in decay_ids
    assert id(params_by_name["stages.2.blocks.0.dwconv.weight"]) in decay_ids
    assert id(params_by_name["stem.0.bias"]) in no_decay_ids
    assert id(params_by_name["head_norm.weight"]) in no_decay_ids
    assert id(params_by_name["stages.2.blocks.0.grn.gamma"]) in no_decay_ids
    assert id(params_by_name["stages.2.blocks.0.grn.beta"]) in no_decay_ids

    # Bare top-level gamma/beta names on a standalone GRN also stay in no_decay.
    bare_grn_groups = adamw_parameter_groups(GlobalResponseNorm(8), weight_decay=0.05)
    assert len(bare_grn_groups) == 1
    assert bare_grn_groups[0]["weight_decay"] == 0.0
    assert len(bare_grn_groups[0]["params"]) == 2


def test_local_store_rejects_nan_metrics_json(tmp_path: Path) -> None:
    store = LocalArtifactStore(root=tmp_path)
    with pytest.raises(ValueError, match="Out of range float values"):
        store.save_metrics("bad__run", {"loss": float("nan")})
    assert not store.metrics_path("bad__run").exists()


def test_cli_runs_synthetic_distinct_end_to_end(tmp_path: Path) -> None:
    exit_code = cli_main(
        [
            "--dataset",
            "synthetic",
            "--arm",
            "Distinct",
            "--sample-size",
            "8",
            "--seed",
            "3",
            "--steps",
            "2",
            "--batch-size",
            "4",
            "--image-size",
            "64",
            "--num-classes",
            "9",
            "--mode",
            "sweep",
            "--device",
            "cpu",
            "--output-dir",
            str(tmp_path),
        ]
    )

    assert exit_code == 0
    store = LocalArtifactStore(root=tmp_path)
    run_id = "synthetic__Distinct__n8__s3"
    assert store.metrics_path(run_id).is_file()
    metrics = store.load_metrics(run_id)
    assert metrics["param_count"] == 3_668_297
    assert metrics["flops_per_image"] == 1_971_982_848
    assert metrics["steps_completed"] == 2
    assert store.checkpoint_path(run_id).is_file()
