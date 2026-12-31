# Looped-convNet

Controlled experimental study of stage-wise weight sharing in compact ConvNeXt V2 architectures under varying real-image sample sizes.

## Architecture

**Block**:
One ConvNeXt V2 residual unit combining a depthwise spatial convolution, normalization, and an inverted pointwise channel-mixing MLP.
_Avoid_: layer, module

**Stage**:
A contiguous sequence of **Blocks** operating at a single spatial resolution between downsampling transitions.
_Avoid_: level, scale

**Pass**:
One full execution of a **Stage**'s sequence of **Blocks** using shared weights.
_Avoid_: loop, iteration, step

**Unfolded Depth**:
The total number of **Block** executions in a **Stage**, equal to its distinct **Blocks** multiplied by its **Passes**.
_Avoid_: effective depth, layer count

**Spatial-Untied Block**:
A repeated **Block** whose channel-mixing weights stay shared across **Passes** while each **Pass** owns an independent depthwise spatial filter.
_Avoid_: partially looped block, hybrid block

**Arm**:
One of the five controlled ConvNeXt V2 model configurations compared on identical data splits (`Distinct`, `Looped`, `Looped-SpatialUntied`, `Narrow`, `Short`).
_Avoid_: variant, model type, baseline, convnet

**Residual Scale**:
Multiplicative factor applied to a repeated **Block**'s residual branch (`1.0` for standard addition, or `1/R` for depth-scaled addition across `R` **Passes**).
_Avoid_: branch gain, damping factor

## Experimentation and execution

**Sample Size**:
The number of labeled training images drawn from a dataset for a **Run**, constructed as nested stratified subsets per seed.
_Avoid_: dataset size, budget

**Step**:
One optimizer parameter update over a single mini-batch of training images.
_Avoid_: iteration, pass

**Run**:
One single training and evaluation execution uniquely identified by dataset, **Arm**, **Sample Size**, and random seed.
_Avoid_: job, trial, experiment

**Pilot**:
A small validation-only set of **Runs** executed before the **Sweep** to tune learning rates, test residual scaling, and measure wall-clock speed.
_Avoid_: dry run, test run

**Sweep**:
The full pre-registered multi-seed matrix of **Runs** evaluated once on the untouched test split.
_Avoid_: benchmark, grid

**Colab Job**:
One remote cloud GPU session that executes an assigned **Shard** of **Runs** and writes results back for merging.
_Avoid_: run, script

**Shard**:
A deterministic subset of **Runs**, partitioned by random seed, assigned to one **Colab Job** so teammates execute the **Sweep** in parallel without overlap.
_Avoid_: batch, chunk, split

**Probe**:
A zero-retraining diagnostic evaluated on a trained checkpoint from a **Run**, such as frozen-head early exit, update-direction cosine, or test-time extra **Passes**.
_Avoid_: evaluation, test
