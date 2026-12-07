# Adaptive lag training profile

`--execution-profile adaptive-lag-v1` uses the existing complete-window DDP assignment, large tiles and per-rank adaptive rematerialization. All heads, slots, source patches and donor channels remain eligible under the original masks. Forward evaluates the native PyTorch operation `table[:, offset]`. During first-order training the supported kernel groups each head/query row’s gradient into 17 clipped lag bins, sums in FP32 and reduces across query rows. Changed summation order may change FP32 rounding in the lag-table gradient.

The certified backend is NVIDIA SM90, PyTorch 2.10.0+cu128 and Triton 3.6.0. Install the optional project extra `lag` on the corresponding Linux system. CPU, non-FP32 bias tables, devices other than SM90, unsupported tiles, deterministic-algorithms mode and missing or other Triton versions use native indexing. Higher-order backward uses PyTorch’s differentiable indexing derivative. The default `recipe` and existing `wide-tiles-v1` preserve the baseline position computation, checkpoint RNG handling and lag gradient. `adaptive-remat-v1` retains native lag gradients.

With the environment, GPU visibility order and reader cache set to those of the formal six-GPU trainer, invoke `bash presets/srsa256/measure_six_gpu.sh DATASET IMMUTABLE_CHECKPOINT NEW_OUTPUT PROFILE` once per profile. Supply the same immutable source checkpoint for both runs, and different new output paths. The launcher uses five warmup and fifty measured updates by default. `PROBE_WARMUP` and `PROBE_UPDATES` configure those counts without changing the original 30,000-step schedule. With the candidate profile, the spare activation budgets are 6,6,6,6,6,0 GiB in global-rank order. Use the same physical mapping as the acceptance configuration.

The trainer restores model, optimizer, RNG state and sampler cursor under its standard checkpoint contract. Throughput measurements skip selection and checkpoint writes and exit after the requested number of updates. `throughput.json` records elapsed time including data loading and DDP, measured step numbers, per-rank peak PyTorch allocated and reserved memory, backend eligibility, installed package versions, Git SHA and the SHA256 fingerprint of the actually imported source files. The maximum rank elapsed time divided by measured updates is the training step estimate. Include actual selection and final-evaluation durations separately when projecting full completion time.

For formal uninterrupted training, use the same training arguments without the three `--throughput-*` flags. The existing checkpoint/resume and run-lock workflow remains applicable. The standalone measurement launcher requires a new output directory and reads its source checkpoint without overwriting it.

## Six-GPU guarded view scheduling

Set `CORPUS` to the replacement 2,016,000-window release, `OUTPUT` to the training checkpoint directory, and use the six qualified H100s in the rank order `CUDA_VISIBLE_DEVICES=0,5,1,3,2,4` (or the corresponding CUDA UUIDs). Launch from this checkout:

```bash
python3 presets/srsa256/run.py --execution-profile guarded-lag-v1
```

The native preset uses seed 17, 30,000 AdamW updates, 24 canonical windows per update, and both original supervision views. It partitions the six heaviest windows across devices subject to the measured per-view envelopes in `h100-six-expanded.json`. A mixed update executes five tasks per rank, an intact-window fallback four. On intact fallbacks it uses full activation rematerialization and retains the lag VJP. The allocator budget applies during training; the normal evaluation batch size uses its own memory requirement.

Recovery and selection checkpoints keep canonical corpus indices, exposure, optimizer, per-rank RNG, exact assignments of both views at each update and a receipt hash. Pass `--resume` with the same OUTPUT to continue. Legacy balanced six-GPU joint checkpoints from the same recipe retain their original four-slot membership, converted to the new two-view address ledger. The one-card microbenchmarks and six-GPU DDP probes used for qualification do not advance these production checkpoints.
