# Run training on Colab T4 via hybrid CLI and thin notebook

We default all training to Google Colab T4 GPUs (15 GB VRAM, `fp16` with `GradScaler`) through a `colab/` folder that wraps the official `google-colab-cli` terminal workflow as the primary job launcher, paired with a thin `.ipynb` notebook that invokes the exact same Python runner entrypoint as a browser and Windows fallback. Using T4 instead of L4 or A100 conserves Colab Pro+ compute units; `--gpu L4` and `--gpu A100` remain explicit overrides (auto-selecting `bf16` when supported).

## Considered Options

- **Colab Pro+ L4 or A100 by default.** Rejected to avoid burning compute credits on compact 1M to 4M parameter models that saturate comfortably on T4.
- **Local training on the 6 GB RTX 3060 laptop.** Rejected to avoid tying up personal hardware when two teammates hold Colab Pro+ entitlements.
- **Notebook-only workflow.** Rejected because large notebooks drift across teammates, break git diffability, and weaken reproducibility.
- **CLI-only without a notebook wrapper.** Rejected because `google-colab-cli` supports Linux and macOS only, blocking any teammate on Windows.

## Consequences

- Training defaults to `fp16` mixed precision with `GradScaler` on T4 (Turing lacks native `bf16` Tensor Cores), switching to `bf16` automatically on L4 or A100.
- All training, sharding, and resume logic must live in standard Python modules called identically by both CLI scripts and the thin `.ipynb` wrapper, supporting shards across two independent Colab Pro+ accounts.
