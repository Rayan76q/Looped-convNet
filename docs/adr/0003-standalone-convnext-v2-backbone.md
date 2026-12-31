# Implement standalone ConvNeXt V2 backbone in Looped-convNet

We implement a clean, standalone PyTorch ConvNeXt V2 module adapted faithfully from `LouisCroix/looped-convnext`'s `ConvNeXtV2Block` (with `LayerNorm2d` and `GRN`) and `RepeatedStage` inside our own repository (`Rayan76q/Looped-convNet`), behind a backbone registry that allows adding a Vision Transformer later without rewriting the runner.

## Considered Options

- **Forking or vendoring `LouisCroix/looped-convnext` directly.** Rejected because its 4-GPU ImageNet DDP boilerplate adds unnecessary complexity for 64x64 single-GPU Colab runs, complicates adding `Looped-SpatialUntied`, `Narrow`, and `Short` controls, and makes oral defense across three teammates harder.

## Consequences

- We must unit-test exact block math, parameter counts, and FLOPs parity across all five arms (`Distinct`, `Looped`, `Looped-SpatialUntied`, `Narrow`, `Short`).
- We must cite Yang et al. (arXiv:2612.37755) and `LouisCroix/looped-convnext` in the repository README and final report.
