"""Seam tests for the Experiment Runner interface."""

from pathlib import Path
from typing import Any

import pytest
import torch
from torch.utils.data import Dataset

from looped_convnext import (
    VALID_RESIDUAL_SCALES,
    DatasetSplitBundle,
    LocalArtifactStore,
    ResidualScaleMode,
    RunConfig,
    RunMode,
    RunResult,
    SyntheticDatasetAdapter,
    build_model,
    registered_arms,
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


def test_registered_arms_and_residual_scales_match_spec() -> None:
    assert registered_arms() == (
        "Distinct",
        "Looped",
        "Looped-SpatialUntied",
        "Narrow",
        "Short",
    )
    assert VALID_RESIDUAL_SCALES == ("1.0", "1/R")


@pytest.mark.parametrize(
    ("arm", "params_9", "params_10", "flops_64_9", "flops_32_10"),
    [
        ("Distinct", 3_668_297, 3_668_554, 1_971_982_848, 492_999_680),
        ("Looped", 963_657, 963_914, 1_971_982_848, 492_999_680),
        ("Looped-SpatialUntied", 1_027_657, 1_027_914, 1_971_982_848, 492_999_680),
        ("Narrow", 949_417, 949_546, 507_840_768, 126_962_176),
        ("Short", 963_657, 963_914, 597_692_928, 149_427_200),
    ],
)
def test_all_five_arms_match_exact_param_and_flop_literals(
    arm: str,
    params_9: int,
    params_10: int,
    flops_64_9: int,
    flops_32_10: int,
) -> None:
    model_9 = build_model(arm, num_classes=9)
    model_10 = build_model(arm, num_classes=10)
    assert model_9.count_parameters() == params_9
    assert model_10.count_parameters() == params_10
    assert model_9.estimate_flops(64) == flops_64_9
    assert model_10.estimate_flops(32) == flops_32_10


@pytest.mark.parametrize(
    ("arm", "decay_count", "no_decay_count"),
    [
        ("Distinct", 34, 82),
        ("Narrow", 34, 82),
        ("Looped", 19, 47),
        ("Short", 19, 47),
        ("Looped-SpatialUntied", 24, 52),
    ],
)
def test_adamw_parameter_groups_all_five_arms(
    arm: str,
    decay_count: int,
    no_decay_count: int,
) -> None:
    model = build_model(arm, num_classes=9)
    groups = adamw_parameter_groups(model, weight_decay=0.05)
    assert len(groups) == 2
    assert groups[0]["weight_decay"] == 0.05
    assert groups[1]["weight_decay"] == 0.0
    assert len(groups[0]["params"]) == decay_count
    assert len(groups[1]["params"]) == no_decay_count

    if arm == "Looped-SpatialUntied":
        params_by_name = dict(model.named_parameters())
        decay_ids = {id(p) for p in groups[0]["params"]}
        no_decay_ids = {id(p) for p in groups[1]["params"]}
        for pass_index in range(6):
            dw_w = f"stages.2.blocks.0.dwconvs.{pass_index}.weight"
            dw_b = f"stages.2.blocks.0.dwconvs.{pass_index}.bias"
            assert id(params_by_name[dw_w]) in decay_ids
            assert id(params_by_name[dw_b]) in no_decay_ids
        assert id(params_by_name["stages.2.blocks.0.grn.gamma"]) in no_decay_ids
        assert id(params_by_name["stages.2.blocks.0.grn.beta"]) in no_decay_ids


def _copy_looped_into_spatial_untied(
    source_state: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    target_state: dict[str, torch.Tensor] = {}
    for name, tensor in source_state.items():
        if name == "stages.2.blocks.0.dwconv.weight":
            for pass_index in range(6):
                target_state[f"stages.2.blocks.0.dwconvs.{pass_index}.weight"] = tensor.clone()
        elif name == "stages.2.blocks.0.dwconv.bias":
            for pass_index in range(6):
                target_state[f"stages.2.blocks.0.dwconvs.{pass_index}.bias"] = tensor.clone()
        else:
            target_state[name] = tensor.clone()
    return target_state


def test_spatial_untied_shares_mlp_and_unties_depthwise_filters_per_pass() -> None:
    torch.manual_seed(123)
    looped = build_model("Looped", num_classes=9)
    untied = build_model("Looped-SpatialUntied", num_classes=9)
    untied.load_state_dict(_copy_looped_into_spatial_untied(looped.state_dict()))

    inputs = torch.randn(2, 3, 64, 64)
    labels = torch.tensor([1, 4], dtype=torch.long)
    criterion = torch.nn.CrossEntropyLoss()

    looped_logits = looped(inputs)
    untied_logits = untied(inputs)
    assert torch.allclose(untied_logits, looped_logits, atol=1e-6, rtol=1e-5)

    criterion(looped_logits, labels).backward()
    criterion(untied_logits, labels).backward()

    looped_params = dict(looped.named_parameters())
    untied_params = dict(untied.named_parameters())

    for suffix in ("pwconv1.weight", "pwconv2.weight", "grn.gamma", "grn.beta"):
        key = f"stages.2.blocks.0.{suffix}"
        looped_grad = looped_params[key].grad
        untied_grad = untied_params[key].grad
        assert looped_grad is not None
        assert untied_grad is not None
        assert torch.allclose(untied_grad, looped_grad, atol=1e-5, rtol=1e-4)

    dw_grads = [
        untied_params[f"stages.2.blocks.0.dwconvs.{p}.weight"].grad for p in range(6)
    ]
    assert all(grad is not None for grad in dw_grads)
    grad_tensors = [grad for grad in dw_grads if grad is not None]
    summed_dw_grad = torch.stack(grad_tensors, dim=0).sum(dim=0)
    looped_dw_grad = looped_params["stages.2.blocks.0.dwconv.weight"].grad
    assert looped_dw_grad is not None
    assert torch.allclose(summed_dw_grad, looped_dw_grad, atol=1e-5, rtol=1e-4)

    for i in range(6):
        assert torch.count_nonzero(grad_tensors[i]) > 0
        for j in range(i + 1, 6):
            assert not torch.allclose(grad_tensors[i], grad_tensors[j], atol=1e-6)

    unperturbed_passes: dict[int, torch.Tensor] = {}
    perturbed_passes: dict[int, torch.Tensor] = {}
    with torch.no_grad():
        untied(inputs, on_pass=lambda idx, feat: unperturbed_passes.__setitem__(idx, feat))
        untied_params["stages.2.blocks.0.dwconvs.3.weight"].add_(0.25)
        untied(inputs, on_pass=lambda idx, feat: perturbed_passes.__setitem__(idx, feat))

    for pass_index in (0, 1, 2):
        assert torch.equal(perturbed_passes[pass_index], unperturbed_passes[pass_index])
    assert not torch.equal(perturbed_passes[3], unperturbed_passes[3])


@pytest.mark.parametrize("arm", ["Looped", "Looped-SpatialUntied"])
def test_residual_scale_one_over_r_scales_stage3_pass_increments(arm: str) -> None:
    torch.manual_seed(42)
    default_model = build_model(arm, num_classes=9)
    full_model = build_model(arm, num_classes=9, residual_scale="1.0")
    scaled_model = build_model(arm, num_classes=9, residual_scale="1/R")
    zero_stage3_model = build_model(arm, num_classes=9, residual_scale="1.0")

    base_state = default_model.state_dict()
    full_model.load_state_dict(base_state)
    scaled_model.load_state_dict(base_state)

    zeroed_state = {k: v.clone() for k, v in base_state.items()}
    zeroed_state["stages.2.blocks.0.pwconv2.weight"].zero_()
    zeroed_state["stages.2.blocks.0.pwconv2.bias"].zero_()
    zero_stage3_model.load_state_dict(zeroed_state)

    inputs = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        default_logits = default_model(inputs)
        full_passes: dict[int, torch.Tensor] = {}
        scaled_passes: dict[int, torch.Tensor] = {}
        z0_passes: dict[int, torch.Tensor] = {}

        full_logits = full_model(
            inputs,
            on_pass=lambda idx, feat: full_passes.__setitem__(idx, feat),
        )
        scaled_model(
            inputs,
            on_pass=lambda idx, feat: scaled_passes.__setitem__(idx, feat),
        )
        zero_stage3_model(
            inputs,
            on_pass=lambda idx, feat: z0_passes.__setitem__(idx, feat),
        )

    assert torch.equal(full_logits, default_logits)
    z0 = z0_passes[0]
    for pass_index in range(6):
        assert torch.equal(z0_passes[pass_index], z0)

    full_delta = full_passes[0] - z0
    scaled_delta = scaled_passes[0] - z0
    assert torch.count_nonzero(full_delta) > 0
    assert torch.allclose(scaled_delta, full_delta / 6.0, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("arm", ["Distinct", "Narrow", "Short"])
def test_non_repeated_arms_are_identical_under_both_residual_scales(arm: str) -> None:
    torch.manual_seed(99)
    full_model = build_model(arm, num_classes=9, residual_scale="1.0")
    scaled_model = build_model(arm, num_classes=9, residual_scale="1/R")
    scaled_model.load_state_dict(full_model.state_dict())

    inputs = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        assert torch.equal(full_model(inputs), scaled_model(inputs))


def test_invalid_residual_scale_raises_in_config_and_registry() -> None:
    with pytest.raises(ValueError, match="residual_scale"):
        RunConfig(
            dataset="synthetic",
            arm="Looped",
            sample_size=8,
            seed=0,
            steps=1,
            batch_size=4,
            image_size=64,
            num_classes=9,
            residual_scale="0.5",  # type: ignore[arg-type]
        )

    with pytest.raises(ValueError, match="residual_scale"):
        build_model("Looped", num_classes=9, residual_scale="0.5")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("arm", "expected_indices", "expected_shape"),
    [
        ("Looped", [0, 1, 2, 3, 4, 5], (2, 256, 16, 16)),
        ("Looped-SpatialUntied", [0, 1, 2, 3, 4, 5], (2, 256, 16, 16)),
        ("Distinct", [0], (2, 256, 16, 16)),
        ("Short", [0], (2, 256, 16, 16)),
        ("Narrow", [0], (2, 128, 16, 16)),
    ],
)
def test_on_pass_observer_reports_stage3_passes_without_mutating_forward(
    arm: str,
    expected_indices: list[int],
    expected_shape: tuple[int, int, int, int],
) -> None:
    torch.manual_seed(7)
    model = build_model(arm, num_classes=9)
    inputs = torch.randn(2, 3, 64, 64)

    observed_indices: list[int] = []
    observed_shapes: list[tuple[int, ...]] = []

    def mutating_observer(pass_index: int, tensor: torch.Tensor) -> None:
        observed_indices.append(pass_index)
        observed_shapes.append(tuple(tensor.shape))
        tensor.zero_()

    with torch.no_grad():
        clean_logits = model(inputs)
        observed_logits = model(inputs, on_pass=mutating_observer)

    assert observed_indices == expected_indices
    assert observed_shapes == [expected_shape] * len(expected_indices)
    assert torch.equal(observed_logits, clean_logits)


@pytest.mark.parametrize(
    ("arm", "residual_scale", "expected_params", "expected_flops"),
    [
        ("Distinct", "1.0", 3_668_297, 1_971_982_848),
        ("Looped", "1.0", 963_657, 1_971_982_848),
        ("Looped", "1/R", 963_657, 1_971_982_848),
        ("Looped-SpatialUntied", "1.0", 1_027_657, 1_971_982_848),
        ("Looped-SpatialUntied", "1/R", 1_027_657, 1_971_982_848),
        ("Narrow", "1.0", 949_417, 507_840_768),
        ("Short", "1.0", 963_657, 597_692_928),
    ],
)
def test_all_five_arms_run_two_steps_and_reload_checkpoint(
    tmp_path: Path,
    arm: str,
    residual_scale: ResidualScaleMode,
    expected_params: int,
    expected_flops: int,
) -> None:
    config = RunConfig(
        dataset="synthetic",
        arm=arm,
        sample_size=8,
        seed=0,
        steps=2,
        batch_size=4,
        image_size=64,
        num_classes=9,
        lr=1e-3,
        warmup_steps=1,
        mode="sweep",
        precision="auto",
        residual_scale=residual_scale,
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

    result = run_experiment(config, adapter, store)

    assert result.run_id == f"synthetic__{arm}__n8__s0"
    assert result.param_count == expected_params
    assert result.flops_per_image == expected_flops
    assert result.steps_completed == 2
    assert torch.isfinite(torch.tensor(result.final_train_loss))
    assert torch.isfinite(torch.tensor(result.val_loss))
    assert torch.isfinite(torch.tensor(result.ema_val_loss))
    assert result.config["residual_scale"] == residual_scale

    reloaded = RunResult.from_dict(store.load_metrics(result.run_id))
    assert reloaded == result

    checkpoint = store.load_checkpoint(result.run_id)
    reloaded_config = RunConfig(**checkpoint["config"])
    assert reloaded_config == config
    restored = build_model(
        reloaded_config.arm,
        num_classes=reloaded_config.num_classes,
        residual_scale=reloaded_config.residual_scale,
    )
    restored.load_state_dict(checkpoint["model_state_dict"])


def test_cli_runs_synthetic_looped_with_residual_scale_one_over_r(tmp_path: Path) -> None:
    exit_code = cli_main(
        [
            "--dataset",
            "synthetic",
            "--arm",
            "Looped",
            "--residual-scale",
            "1/R",
            "--sample-size",
            "8",
            "--seed",
            "5",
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
    run_id = "synthetic__Looped__n8__s5"
    metrics = store.load_metrics(run_id)
    assert metrics["param_count"] == 963_657
    assert metrics["flops_per_image"] == 1_971_982_848
    assert metrics["config"]["residual_scale"] == "1/R"


def test_auto_precision_ignores_emulated_bf16_on_t4(monkeypatch: pytest.MonkeyPatch) -> None:
    # On a T4, PyTorch reports bf16 as supported unless emulation is excluded,
    # but cuDNN has no bf16 engine for the training convolutions there.
    def t4_bf16_supported(including_emulation: bool = True) -> bool:
        return including_emulation

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", t4_bf16_supported)

    policy = resolve_precision_policy("auto", "cuda")

    assert policy.resolved_precision == "fp16"
    assert policy.use_grad_scaler is True
    with pytest.raises(ValueError, match="native bf16"):
        resolve_precision_policy("bf16", "cuda")
