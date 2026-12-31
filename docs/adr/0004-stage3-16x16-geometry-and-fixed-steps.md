# Use 16x16 Stage 3 geometry and fixed Steps across Sample Sizes

We use a compact three-**Stage** ConvNeXt V2 geometry (`Mid-3stage`, widths `(64, 128, 256)`, stride-2 stem, Stage 1 to Stage 2 2x downsample, and Stage 2 to Stage 3 1x1 projection) with Stage 1 and Stage 2 depths `(2, 2)` and Stage 3 **Unfolded Depth** 6 (`d=6, r=1` for `Distinct` and `Narrow`; `d=1, r=6` for `Looped` and `Looped-SpatialUntied`; `d=1, r=1` for `Short`), yielding Stage resolutions `(32, 16, 16)` on 64x64 PathMNIST and `(16, 8, 8)` on 32x32 CIFAR-10. `Narrow` uses Tensor-Core-aligned widths `(32, 64, 128)` to match `Looped`'s parameter count within 1.6% (949,417 vs 963,657 on 9 classes). All **Runs** train for the same fixed budget of 6,000 optimizer **Steps** at batch size 128 across every **Sample Size** (following Bornschein et al., 2020) so scarce-data **Runs** do not get confounded with fewer parameter updates.

## Considered Options

- **`Nano-3stage` widths `(80, 160, 320)` with a stride-1 stem.** Rejected because 4.57 GFLOPs per image pushes a 100-**Run** PathMNIST **Sweep** to roughly 35 to 40 Colab T4 hours, blowing past our credit budget.
- **Fixed number of epochs across Sample Sizes.** Rejected because training on 450 images for the same epoch count as 89,996 images confounds data scarcity with under-training.

## Consequences

- `Distinct`, `Looped`, and `Looped-SpatialUntied` execute identical FLOPs per image (~1.97 GFLOPs at 64x64), cutting the estimated 100-**Run** PathMNIST **Sweep** to roughly 9.0 Colab T4 hours total (~4.5 hours per Pro+ account).
- `Distinct` has 3,668,297 parameters on 9 classes (3,668,554 on 10 classes), `Looped` and `Short` have 963,657 (963,914), `Looped-SpatialUntied` has 1,027,657 (1,027,914), and `Narrow` has 949,417 (949,546).
- The exact same backbone runs on both 64x64 PathMNIST and 32x32 CIFAR-10 without architectural changes.
- Small **Sample Sizes** cycle through the training set multiple times to reach 6,000 **Steps**, making batch sizing `min(batch_size, len(train))` necessary so small subsets always yield updates.
