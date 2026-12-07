#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 4 ]]; then
    echo "usage: bash measure_six_gpu.sh DATASET IMMUTABLE_CHECKPOINT NEW_OUTPUT {wide-tiles-v1|adaptive-lag-v1}" >&2
    exit 2
fi
dataset=$1
checkpoint=$2
output=$3
profile=$4
case "$profile" in
    wide-tiles-v1) memory=(0) ;;
    adaptive-lag-v1) memory=(6 6 6 6 6 0) ;;
    *) echo "Unsupported comparison profile: $profile" >&2; exit 2 ;;
esac
[[ -f "$checkpoint" && -d "$dataset/train" && ! -e "$output" ]] ||
    { echo "Provide an existing split corpus, a checkpoint file and a new output path" >&2; exit 2; }
code_root="$(cd "$(dirname "$0")/../.." && pwd)"
dataset="$(realpath "$dataset")"
checkpoint="$(realpath "$checkpoint")"
output="$(realpath -m "$output")"
cd "$code_root"
export PYTHONPATH="$code_root${PYTHONPATH:+:$PYTHONPATH}"
exec python3 -m torch.distributed.run --standalone --nproc-per-node=6 -m shifted_attention.train \
    --dataset "$dataset" --output "$output" --system F --stream-width 256 --seed 17 \
    --steps 30000 --warmup 3000 --global-batch 24 --microbatch 1 --eval-batch 2 --workers 1 \
    --interval 8000 --recovery-interval 1000 --channel-chunk 16 --source-chunk 128 \
    --time-chunk 64 --patch-chunk 8 --checkpoint-blocks --checkpoint-decoder --balance-ranks \
    --aux-reconstruction --execution-profile "$profile" --activation-extra-gib "${memory[@]}" \
    --throughput-from-checkpoint "$checkpoint" --throughput-warmup "${PROBE_WARMUP:-5}" \
    --throughput-updates "${PROBE_UPDATES:-50}"
