"""Seam tests for the Experiment Runner interface."""

from pathlib import Path

import pytest
import torch

from looped_convnext import (
    DatasetSplitBundle,
    LocalArtifactStore,
    RunConfig,
    RunMode,
    SyntheticDatasetAdapter,
    adamw_parameter_groups,
    build_model,
    resolve_precision_policy,
    run_experiment,
)


def test_distinct_two_step_run_persists_metrics_and_checkpoint(tmp_path: Path) -> None:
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

    reloaded_metrics = store.load_metrics(result.run_id)
    assert reloaded_metrics["run_id"] == result.run_id
    assert reloaded_metrics["param_count"] == 3_668_297
    assert reloaded_metrics["flops_per_image"] == 1_971_982_848
    assert reloaded_metrics["resolved_precision"] == "fp32"
    assert reloaded_metrics["steps_completed"] == 2
    assert reloaded_metrics["val_acc"] == result.val_acc
    assert reloaded_metrics["ema_val_acc"] == result.ema_val_acc

    checkpoint = store.load_checkpoint(result.run_id)
    assert "model_state_dict" in checkpoint
    assert "ema_state_dict" in checkpoint
    assert "config" in checkpoint
    assert checkpoint["config"]["arm"] == "Distinct"


def test_fixed_steps_cycle_small_sample_deterministically_with_ema(tmp_path: Path) -> None:
    config = RunConfig(
        dataset="synthetic",
        arm="Distinct",
        sample_size=10,
        seed=7,
        steps=5,
        batch_size=4,
        image_size=32,
        num_classes=9,
        lr=1e-2,
        warmup_steps=1,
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

    assert res_a.steps_completed == 5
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


class _ExplodingTestDataset(torch.utils.data.Dataset[tuple[torch.Tensor, int]]):
    def __len__(self) -> int:
        raise AssertionError("Pilot mode must never inspect bundle.test")

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        raise AssertionError("Pilot mode must never read bundle.test")


class _TestLeakAdapter:
    def load_splits(
        self,
        *,
        sample_size: int,
        seed: int,
        mode: RunMode,
    ) -> DatasetSplitBundle:
        base = SyntheticDatasetAdapter(
            image_size=32,
            num_classes=10,
            train_pool_size=16,
            val_size=6,
            test_size=6,
        ).load_splits(sample_size=sample_size, seed=seed, mode=mode)
        return DatasetSplitBundle(
            train=base.train,
            val=base.val,
            test=_ExplodingTestDataset(),
            num_classes=10,
            image_size=32,
        )


def test_pilot_mode_refuses_to_evaluate_supplied_test_split(tmp_path: Path) -> None:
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

    result = run_experiment(config, _TestLeakAdapter(), store)

    assert result.mode == "pilot"
    assert result.param_count == 3_668_554
    assert result.flops_per_image == 492_999_680
    assert result.test_loss is None
    assert result.test_acc is None
    assert result.ema_test_loss is None
    assert result.ema_test_acc is None


def test_unregistered_arm_raises_value_error() -> None:
    with pytest.raises(ValueError, match="Unknown Arm"):
        build_model("NoSuchArm", num_classes=9)


def test_adamw_parameter_groups_exclude_1d_biases_and_grn() -> None:
    model = build_model("Distinct", num_classes=9)
    groups = adamw_parameter_groups(model, weight_decay=0.05)
    assert len(groups) == 2
    by_name = {group["group_name"]: group for group in groups}
    assert by_name["decay"]["weight_decay"] == 0.05
    assert by_name["no_decay"]["weight_decay"] == 0.0

    no_decay_ids = {id(param) for param in by_name["no_decay"]["params"]}
    decay_ids = {id(param) for param in by_name["decay"]["params"]}
    for name, param in model.named_parameters():
        if param.ndim == 1 or name.endswith((".bias", ".gamma", ".beta")):
            assert id(param) in no_decay_ids, f"expected {name} in no_decay"
        else:
            assert id(param) in decay_ids, f"expected {name} in decay"


def test_cli_runs_synthetic_distinct_end_to_end(tmp_path: Path) -> None:
    from looped_convnext.cli import main

    exit_code = main(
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
    assert store.has_metrics(run_id)
    metrics = store.load_metrics(run_id)
    assert metrics["param_count"] == 3_668_297
    assert metrics["flops_per_image"] == 1_971_982_848
    assert metrics["steps_completed"] == 2
    assert store.checkpoint_path(run_id).is_file()




