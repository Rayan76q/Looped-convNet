# Looped-convNet

Controlled experimental study of stage-wise weight sharing in compact ConvNeXt V2 architectures under varying real-image **Sample Sizes**.

## Research question and hypotheses

In a compact three-**Stage** ConvNeXt V2 (`Mid-3stage`, widths `(64, 128, 256)`), does repeating a single Stage 3 **Block** for six **Passes** outperform six distinct Stage 3 **Blocks** when training images are scarce, and does any gain come from weight sharing rather than having fewer parameters?

All five **Arms** share identical data splits, a fixed budget of 6,000 optimizer **Steps** at batch size 128, and AdamW with linear warmup plus cosine decay. On PathMNIST 64x64 (89,996 train, 10,004 val, 7,180 cross-center test, 9 classes), we evaluate four nested stratified **Sample Sizes** (`450`, `2250`, `9000`, `89996`) across five paired seeds (`0, 1, 2, 3, 4`). On CIFAR-10 (10 classes), we run the two extreme **Sample Sizes** (`500`, `45000`) as a cross-domain confirmation check.

Let `Delta(N) = acc(Looped) - acc(Distinct)` in percentage points, paired across seeds using EMA test accuracy after a validation-only **Pilot** freezes per-**Arm** learning rates and **Residual Scale**:

- `H1`: `Delta(450) - Delta(89996) >= 2.0 pp` (confirmed if 95% CI lower bound is at least 2.0, refuted if upper bound is below 2.0, inconclusive otherwise).
- `H2`: `Delta(89996) < 0.0 pp` (`Distinct` beats `Looped` at full **Sample Size**).
- `H3`: At `N=450`, `Looped` beats both `Narrow` and `Short` (both 95% paired CI lower bounds strictly above 0.0).

## Controlled Arms

Every **Arm** uses `LayerNorm2d` and `GlobalResponseNorm` with zero `BatchNorm` layers, producing Stage resolutions `(32, 16, 16)` on 64x64 PathMNIST and `(16, 8, 8)` on 32x32 CIFAR-10.

| Arm | Widths | Stage 3 `(d, r)` | Params (9 classes) | Params (10 classes) | FLOPs/img (64x64) |
| --- | --- | --- | ---: | ---: | ---: |
| `Distinct` | `(64, 128, 256)` | `(6, 1)` | 3,668,297 | 3,668,554 | ~1.97 G |
| `Looped` | `(64, 128, 256)` | `(1, 6)` | 963,657 | 963,914 | ~1.97 G |
| `Looped-SpatialUntied` | `(64, 128, 256)` | `(1, 6)` | 1,027,657 | 1,027,914 | ~1.97 G |
| `Narrow` | `(32, 64, 128)` | `(6, 1)` | 949,417 | 949,546 | ~0.51 G |
| `Short` | `(64, 128, 256)` | `(1, 1)` | 963,657 | 963,914 | ~0.60 G |

`Looped-SpatialUntied` keeps channel-mixing MLPs, norms, and GRN weights shared across **Passes** while assigning an independent 7x7 depthwise filter to each **Pass** (+6.6% parameters, zero extra FLOPs). `Narrow` matches `Looped`'s parameter count within 1.6%. `Short` isolates the effect of the five extra **Passes**.

## Local CPU development setup

Do not train real experiments on the local laptop GPU. Automated tests run fast on CPU with synthetic in-memory data and temporary directories.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-dev-cpu.txt
.venv/bin/pip install --no-deps --no-build-isolation -e .
.venv/bin/ruff check src tests colab
.venv/bin/mypy src tests colab
.venv/bin/pytest -v
```

Console scripts installed into `.venv/bin/`:

- `looped-run`: single **Run** entrypoint.
- `looped-shard`: resumable **Pilot** and **Sweep** **Shard** runner.
- `looped-probe`: zero-retraining mechanistic **Probes** (single checkpoint or `--all-checkpoints`).
- `looped-colab`: hybrid **Colab Job** launcher (also executable via `python colab/launch.py`).
- `looped-analyze`: **Shard** JSON merger, `H1`/`H2`/`H3` evaluator, and defense figure renderer.

## Colab authentication and credit conservation

All **Colab Jobs** default to `--gpu T4` (15 GB VRAM, automatic `fp16` with `GradScaler`) to stretch Colab Pro+ compute units across the full **Sweep**. Pass `--gpu L4` or `--gpu A100` only as an explicit override; `bf16` without `GradScaler` activates automatically when the GPU supports native `bf16`.

Estimated compute for the 100-**Run** PathMNIST **Sweep** at `Mid-3stage` geometry is roughly 9.0 T4 hours total (about 5.4 hours for the 60 **Runs** of account A and 3.6 hours for the 40 **Runs** of account B). This is a pre-launch estimate; the **Pilot** report replaces it with a measured value.

Every `submit` provisions a new VM that keeps consuming compute units after its **Runs** finish. Fetch its outputs, then stop it before submitting the next **Colab Job**.

Linux and macOS setup:

```bash
pip install google-colab-cli
colab whoami
```

The first `colab` command opens a browser sign-in, and `colab whoami` then prints the active account. Each `submit` also asks you to approve Google Drive access: pick the same account that `colab whoami` reports, otherwise the mount fails and the **Colab Job** stops before training. Run `colab logout` to switch accounts.

## Named presets

Both the terminal launcher (`looped-colab` / `python colab/launch.py`) and the browser notebook (`colab/runner.ipynb`) share six named presets, all defaulting to `--gpu T4`:

| Preset | Entrypoint | Dataset | Mode | Seeds | Purpose |
| --- | --- | --- | --- | --- | --- |
| `smoke-test` | `shard_cli` | `pathmnist` | `pilot` | `0` | One 20-**Step** validation-only T4 check (`Distinct`, `N=450`, no checkpoint saved) |
| `pilot` | `shard_cli` | `pathmnist` | `pilot` | `0` | Validation-only **Pilot** sweeping learning rates and **Residual Scale** (`1.0`, `1/R`) |
| `pathmnist-sweep-a` | `shard_cli` | `pathmnist` | `sweep` | `0,1,2` | Account A **Shard** (60 PathMNIST **Runs**) |
| `pathmnist-sweep-b` | `shard_cli` | `pathmnist` | `sweep` | `3,4` | Account B **Shard** (40 PathMNIST **Runs**) |
| `cifar10-confirm` | `shard_cli` | `cifar10` | `sweep` | `0,1,2,3,4` | Extreme **Sample Size** confirmation (`500`, `45000`, 50 **Runs**) |
| `probes` | `probe_cli` | `pathmnist` | `sweep` | `0,1,2,3,4` | Batch zero-retraining **Probes** across saved Drive checkpoints (`--all-checkpoints`) |

## Running Jobs from Linux and macOS CLI

`looped-colab` and `python colab/launch.py` accept identical arguments. When forwarding flags that begin with `--` into `--extra-arg`, use `--extra-arg=<flag>` so `argparse` treats the value as data rather than a launcher option.

1. Run the T4 smoke test first:

```bash
looped-colab submit --preset smoke-test
looped-colab stop --session lc-smoke-test-pathmnist-s0
```

2. Run the validation-only **Pilot** (test split locked out in code):

```bash
looped-colab submit --preset pilot
looped-colab fetch --session lc-pilot-pathmnist-s0 --local-dir results/pilot
looped-colab stop --session lc-pilot-pathmnist-s0
```

Read `results/pilot/pilot_report__pathmnist__s0.json` to inspect the Go/No-Go decision, wall-clock seconds per **Run**, peak VRAM, and frozen `recommended_lr_per_arm` plus `recommended_residual_scale`.

3. Split the PathMNIST **Sweep** across both Colab Pro+ accounts, forwarding the frozen Pilot settings (replace placeholders with the Pilot report values):

```bash
# Account A (seeds 0,1,2)
looped-colab submit --preset pathmnist-sweep-a \
  --extra-arg=--lr-per-arm \
  --extra-arg="Distinct=0.001,Looped=0.001,Looped-SpatialUntied=0.001,Narrow=0.001,Short=0.001" \
  --extra-arg=--residual-scale \
  --extra-arg=1/R

# Account B (seeds 3,4)
looped-colab submit --preset pathmnist-sweep-b \
  --extra-arg=--lr-per-arm \
  --extra-arg="Distinct=0.001,Looped=0.001,Looped-SpatialUntied=0.001,Narrow=0.001,Short=0.001" \
  --extra-arg=--residual-scale \
  --extra-arg=1/R
```

4. Once the **Sweep** sessions are stopped, run zero-retraining **Probes** on each account, then the CIFAR-10 confirmation on either account with the same frozen settings:

```bash
# Account A
looped-colab submit --preset probes --seeds 0,1,2

# Account B
looped-colab submit --preset probes --seeds 3,4

# Either account
looped-colab submit --preset cifar10-confirm \
  --extra-arg=--lr-per-arm \
  --extra-arg="Distinct=0.001,Looped=0.001,Looped-SpatialUntied=0.001,Narrow=0.001,Short=0.001" \
  --extra-arg=--residual-scale \
  --extra-arg=1/R
```

5. Override GPU only when you intentionally accept higher credit burn, and keep the frozen Pilot settings:

```bash
looped-colab submit --preset pathmnist-sweep-a --gpu L4 \
  --extra-arg=--lr-per-arm \
  --extra-arg="Distinct=0.001,Looped=0.001,Looped-SpatialUntied=0.001,Narrow=0.001,Short=0.001" \
  --extra-arg=--residual-scale \
  --extra-arg=1/R

looped-colab submit --preset pathmnist-sweep-a --gpu A100 \
  --extra-arg=--lr-per-arm \
  --extra-arg="Distinct=0.001,Looped=0.001,Looped-SpatialUntied=0.001,Narrow=0.001,Short=0.001" \
  --extra-arg=--residual-scale \
  --extra-arg=1/R
```

6. Check status, fetch lightweight JSON outputs, and stop sessions. `fetch` reads Google Drive through a live session, so always fetch before you stop:

```bash
looped-colab status

# Account A
looped-colab fetch --session lc-probes-pathmnist-s0-1-2 --local-dir results/shard_a
looped-colab stop --session lc-probes-pathmnist-s0-1-2

# Account B
looped-colab fetch --session lc-probes-pathmnist-s3-4 --local-dir results/shard_b
looped-colab stop --session lc-probes-pathmnist-s3-4

# Account that ran the CIFAR-10 confirmation
looped-colab fetch --session lc-sweep-cifar10-s0-1-2-3-4 --local-dir results/cifar10
looped-colab stop --all
```

Fetching from the **Probe** session also returns the **Sweep** metrics, because both sit in the same Drive folder.

If a **Colab Job** disconnects mid-**Shard**, run `colab sessions` and stop the old session with `looped-colab stop --session <name>` before you resubmit the exact same command. `submit` always provisions a new VM, so skipping this step can leave the first VM consuming compute units and writing to the same Drive files. Resume is enabled by default (`--resume`) and skips every **Run** and **Probe** whose valid JSON output already exists on Google Drive.

Resume matches a finished **Run** on dataset, **Arm**, **Sample Size**, seed, mode, and **Step** count, but not on learning rate or **Residual Scale**. If you launched a **Sweep** with the wrong settings, resubmit it with `--no-resume`.

If a **Sweep** **Run** diverges (non-finite loss), the **Shard** records it under `diverged_run_errors` in its `shard_summary__*.json` report and continues with the next **Run**. A diverged **Run** keeps no metrics or checkpoint, so `looped-analyze` counts it as missing and resubmitting the same command retries it. Report any **Run** that still diverges, because its seed drops out of the paired comparisons.

## Running Jobs from Windows and browser notebook

Because `google-colab-cli` supports Linux and macOS only, teammates on Windows or browsers use [colab/runner.ipynb](colab/runner.ipynb). It executes the exact same Python runner entrypoint as `looped-colab`.

1. Open `colab/runner.ipynb` in Google Colab and confirm the runtime accelerator is `T4 GPU` (switch to `L4` or `A100` only as an explicit override).
2. In the parameter cell, set `PRESET` (required) to one of `"smoke-test"`, `"pilot"`, `"pathmnist-sweep-a"`, `"pathmnist-sweep-b"`, `"cifar10-confirm"`, or `"probes"`.
3. For the **Sweep** and CIFAR-10 presets, add the frozen Pilot arguments to `EXTRA_ARGS`, for example `("--lr-per-arm", "Distinct=0.001,...", "--residual-scale", "1/R")`.
4. Leave `GPU = "T4"` and `RESUME = True`, then run the cells in order to mount Google Drive, clone or update the repository, install the package, and execute the assigned **Shard** or **Probe** job.
5. Disconnect and delete the runtime as soon as execution completes.

## Google Drive checkpoints and git JSON sync workflow

- Heavy `.pt` checkpoints remain on Google Drive under `/content/drive/MyDrive/Looped-convNet/outputs/checkpoints/`. Never commit `.pt` files to git or Git LFS.
- `looped-colab fetch` recursively downloads `.json` files (`metrics/`, `probes/`, and summary reports) and skips `checkpoints/` at every depth.
- Every output file uses a deterministic identifier (`<dataset>__<arm>__n<sample_size>__s<seed>` for **Runs**, `<run_id>__<split>__<ema|online>` for **Probes**), so Account A (`0,1,2`) and Account B (`3,4`) never overwrite each other's files.
- Commit each teammate's fetched JSON folders (for example `results/shard_a/` and `results/shard_b/`) into git, pull both **Shards**, and run local analysis:

```bash
looped-analyze \
  --shard-dirs results/shard_a results/shard_b \
  --output-dir results/analysis \
  --dataset pathmnist
```

Run the same command with `--shard-dirs results/cifar10 --output-dir results/analysis_cifar10 --dataset cifar10` for the CIFAR-10 confirmation.

`looped-analyze` validates completeness, raises an error on conflicting duplicate `run_id` or logical **Probe** keys, prints lightweight JSON containing explicit `H1`/`H2`/`H3` verdicts to stdout, and writes:

- `sample_size_summary.csv`, `hypothesis_verdicts.csv`, `mcnemar_summary.csv`
- `analysis_report.md` and lightweight `analysis_summary.json`
- `sample_size_curves.png`, `probe_early_exit_and_cosine.png`, `probe_calibration_curves.png`, `probe_paired_error_grid.png`

## Citations

Primary anchor paper and reference implementation:

- Yang, Moon, and Bhattad (2026), *ConvNets Beat Transformers in Parameter-Matched Looped Vision Models* (`arXiv:2612.37755`) and reference repository [`LouisCroix/looped-convnext`](https://github.com/LouisCroix/looped-convnext).

Supporting references informing the experimental controls and **Probes**:

- Chen et al. (2026), `arXiv:2609.19107` (looping under repeated data and scaling laws).
- Zeng et al. (2026), `arXiv:2612.13385` (weight sharing under repeated trajectories).
- Hotta et al. (2026), `arXiv:2611.06206` (parameter-count controls under scarce data).
- Loop-muP (2026), `arXiv:2606.18524` (`1/R` **Residual Scale** stability).
- Ivars Grimalt (2026), `arXiv:2612.06303` (mechanistic **Probes** and update alignment).
- Bornschein et al. (2020), `arXiv:2009.12583` (fixed optimization budget across **Sample Sizes**).

Dataset: PathMNIST from MedMNIST v2 (CC BY 4.0) and CIFAR-10.

## AI-usage disclosure

Our team used AI coding assistants during repository setup, standalone PyTorch implementation, test authoring, code review, and documentation drafting. Before the defense, the team completes this statement with the tools used and the checks each member performed. Automated tests execute exclusively on CPU with synthetic fixtures and independent analytical expected literals (exact parameter counts, hand-derived FLOPs, Student-t critical values, and exact binomial McNemar p-values). Real training **Runs** execute on Google Colab from committed git revisions, and all reported defense figures derive directly from saved JSON artifacts produced by `looped-analyze`.
