# SRSA-ACER

SRSA-ACER detects anomalies at each time point and ranks candidate root channels. Eight SRSA blocks maintain two streams of width 256. Two channel-pooling seeds summarize every eight-point patch into one shared 512-dimensional evidence vector. The point classifier emits eight logits per patch. The RCA head redistributes evidence across channels before aggregating it in time. Its gated residual output produces a score per channel and patch, and masked temporal log-mean-exp gives one root score per channel. The three pretraining losses are point BCE, per-window ZLPR, and masked reconstruction MSE on a second view. The model contains **24,260,697 parameters** during training and **23,731,025** after removing the reconstruction modules.

**Current architecture** is `srsa-acer-patch-w256-v2`, with `normalization_mode=slot_channel_time`. For each sample, head, receiver patch and evidence patch, compute the content score and its log-softmax over **all valid receiving channels**. Add the signed lag bias, then normalize over valid evidence patches for each receiving channel and patch. Keys and values are shared across channels. With a single valid receiver the content score cancels and lag alone determines its time weights. A channel may receive a low share at every evidence patch and still have time weights summing to one.

The loader selects the corresponding version from checkpoint metadata. Historical `srsa-acer-patch-w256-v1` weights use `ACERConfig` and `temporal_softmax`. The original encoder and independent task heads use [SRSA](SRSA-BASELINE.md).

## Input and inference

```python
from shifted_attention.config import SlotACERConfig
from shifted_attention.model import SRSAACER

model = SRSAACER(SlotACERConfig.for_system("F", stream_width=256))
# values, observed: [B,T,N]; time and row_valid: [B,T]; channel_valid: [B,N].
# values are normalized per the external protocol; represent missingness explicitly.
out = model(values, observed, time, channel_valid, row_valid, tasks="both")
# root_logits/root_valid: [B,N]; anomaly_logits/anomaly_valid: [B,T].
```

`tasks="tsad"` evaluates the point path and `tasks="rca"` evaluates the evidence and RCA path. Inference takes observed signals and validity masks. The production CUDA reader tiles the full evidence trajectory. Clipping at ±8 selects one of 17 bias buckets, including all faraway patches. A materialized score matrix for one 8,192-point, 128-channel window would require 2 GiB in BF16 for eight heads. The CUDA forward and backward traverse bounded local tiles and accumulate the full receiver competition within each tile.

For external inference with more than 128 channels, `model.eval()` with the default `acer_backend="auto"` uses the exact, time-tiled PyTorch reader. Its temporary score memory grows linearly with channel count for fixed tile sizes. All receivers participate in each competition. Explicit `acer_backend="triton"` requires a fused-supported width. Training on the published corpus always fits the 128-channel bound.

## Installation and numerical qualification

Use the project’s PyTorch environment (cloud reference: torch 2.10.0+cu128, Triton 3.6.0 on six H100s). From the repository root:

```bash
python -m pip install -e '.[test,lag]'
python -m pytest -q
python -m shifted_attention.acer_qualification --normalization-mode slot_channel_time --device cuda
```

## Six-GPU launch

Publish all modifications first. Check out the verified GitHub SHA on the node. The node launcher uses the existing `zhangchen` dataset and runtime; for a different cluster adapt only its environment paths and qualify the hardware again. Supply an empty, unique per-revision artifacts directory.

```bash
export EXPECTED_SHA="$(git rev-parse HEAD)"   # independently verify against GitHub main
export ARTIFACTS="/data1/zhangchen/2026-12-07/srsa-acer-slot/$EXPECTED_SHA"
bash launch_acer/node.sh qualify
bash launch_acer/node.sh train
# After an interruption, use the same SHA, policy, receipt and artifacts:
# bash launch_acer/node.sh resume
```

Qualification checks the memory envelope and compares the six-rank formal dual-view loop against a 72-hour budget. Geometry workloads use disposable weights; timing uses the production corpus, sampler, optimizer and normalized losses, with 8 warm-up updates followed by 96 timed updates. Qualification never consumes a formal checkpoint slot. The accepted run restarts at step zero with seed 17, global batch 24, 30,000 optimizer updates, 3,000 warm-up steps, 1,000-step recovery files and model selection at 8k/16k/24k/30k. The dataset and validation/test splits are not subsampled. Receipts include GPU UUID, per-rank peak allocated/reserved memory, actual timings and code identity. The deadline gate combines the measured update time, a 10% training margin, and a separate six-rank timing estimate for validation and checkpoint I/O. The complete run uses the original split sizes. Shared-node throughput can change after launch.

Original encoder lineage: [ayumurephael/SRSA at a972ea3](https://github.com/ayumurephael/SRSA/tree/a972ea314620b104a7f767b6911d28d908308c49).
