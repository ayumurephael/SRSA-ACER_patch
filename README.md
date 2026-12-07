# SRSA-ACER

An offline multivariate time-series model for point anomaly detection and multi-root channel ranking. Eight trainable SRSA blocks keep the time and relation streams at 256 dimensions each. At every eight-point patch two channel-pooling seeds produce a shared 512-dimensional evidence vector. An affine head emits eight point logits. Each channel-patch query independently reads the full evidence trajectory using gated, signed-lag cross-attention with shared keys/values; a masked log-mean-exp pools block scores into one channel score. The three training terms are point BCE, per-window ZLPR, and masked reconstruction MSE on a separate corrupted view. Training: **24,260,697 parameters**; inference: **23,731,025**. Sigmoid root scores are ranking confidences.

Use `shifted_attention.config.ACERConfig` and `shifted_attention.model.SRSAACER`. The archival `SRSA` class and [original README](SRSA-BASELINE.md) apply to the previous parallel-head baseline. Its capacity files and command examples are **not** production ACER configurations.

## Input and inference

```python
from shifted_attention.config import ACERConfig
from shifted_attention.model import SRSAACER

model = SRSAACER(ACERConfig.for_system("F", stream_width=256))
# values, observed: [B,T,N]; time and row_valid: [B,T]; channel_valid: [B,N].
# values are normalized per the external protocol; represent missingness explicitly.
out = model(values, observed, time, channel_valid, row_valid, tasks="both")
# root_logits/root_valid: [B,N]; anomaly_logits/anomaly_valid: [B,T].
```

`tasks="tsad"` skips ACER; `tasks="rca"` keeps system evidence but skips the point classifier. Inference does not need root labels or a causal graph. The production CUDA reader tiles the full attention domain instead of truncating it; clipping at ±8 refers to the lookup table only. GPU compute remains quadratic in patches.

## Installation and numerical qualification

Use the project’s PyTorch environment (cloud reference: torch 2.10.0+cu128, Triton 3.6.0 on six H100s). From the repository root:

```bash
python -m pip install -e '.[test,lag]'
python -m pytest -q tests/test_acer_kernel.py
python -m shifted_attention.acer_qualification --device cuda
```

## Six-GPU launch

Publish all modifications first. Check out the verified GitHub SHA on the node. The node launcher uses the existing `zhangchen` dataset and runtime; for a different cluster adapt only its environment paths and qualify the hardware again. Supply an empty, unique per-revision artifacts directory.

```bash
export EXPECTED_SHA="$(git rev-parse HEAD)"   # independently verify against GitHub main
export ARTIFACTS="/data1/zhangchen/2026-12-07/srsa-acer/$EXPECTED_SHA"
bash launch_acer/node.sh qualify
bash launch_acer/node.sh train
# After an interruption, use the same SHA, policy, receipt and artifacts:
# bash launch_acer/node.sh resume
```

Qualification checks the memory envelope and compares the six-rank formal dual-view loop against a 72-hour budget. Geometry workloads use disposable weights; timing uses the production corpus, sampler, optimizer and normalized losses, with 8 warm-up updates followed by 96 timed updates. Qualification never consumes a formal checkpoint slot. The accepted run restarts at step zero with seed 17, global batch 24, 30,000 optimizer updates, 3,000 warm-up steps, 1,000-step recovery files and model selection at 8k/16k/24k/30k. The dataset and validation/test splits are not subsampled. Receipts include GPU UUID, per-rank peak allocated/reserved memory, actual timings and code identity. The time estimate includes an explicit margin; shared-node throughput can change after launch.

Original encoder lineage: [ayumurephael/SRSA at a972ea3](https://github.com/ayumurephael/SRSA/tree/a972ea314620b104a7f767b6911d28d908308c49).
