# Use PathMNIST as primary dataset and CIFAR-10 for confirmation

We use PathMNIST (MedMNIST v2, 64x64 RGB, 9 colorectal histology tissue classes, CC BY 4.0) as the primary real-data benchmark, paired with CIFAR-10 at extreme sample sizes (`N=500` and `full`) as a cross-domain confirmation check. PathMNIST separates 89,996 training and 10,004 validation patches (NCT-CRC-HE-100K) from a 7,180-patch test set (CRC-VAL-HE-7K) collected at a different clinical center, eliminating spatial tile leakage while satisfying the course requirement for real data.

## Considered Options

- **EuroSAT RGB as primary.** Rejected because random splits can place geographically adjacent satellite tiles on both sides of train and test.
- **Synthetic puzzle benchmarks (ARC-AGI, Sudoku-Extreme, mazes).** Rejected because they violate the real-data requirement and suffer from `puzzle_id` memorization confounds documented in 2025-2026 audits.
- **ImageNet-1K.** Infeasible for a 100-run multi-seed sweep on Colab.

## Consequences

- PathMNIST histology slides are rotation-invariant, so 90-degree rotations and horizontal or vertical flips are valid augmentations there, whereas CIFAR-10 confirmation runs must restrict augmentations to horizontal flips and crops.
- Cross-center test shift makes PathMNIST a stricter generalization test than in-distribution splits.
