#!/usr/bin/env bash
# Run from an immutable verified checkout. Artifacts must be on shared storage.
set -euo pipefail
: "${EXPECTED_SHA:?set the verified GitHub main SHA}"
: "${ARTIFACTS:?set a new directory for this exact build}"
[[ "$(git rev-parse HEAD)" = "$EXPECTED_SHA" ]]
[[ -z "$(git status --porcelain --untracked-files=no)" ]]
source /home/zhangchen/2026-11-26/research-platform/env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_DEVICE_ORDER=PCI_BUS_ID
export SRSA_INDEX_CACHE=/data1/zhangchen/2026-12-04/reader-cache
export CORPUS=/data1/zhangchen/2026-12-04/release-2016k-data-generator
mkdir -p "$ARTIFACTS"
exec 9>"$ARTIFACTS/launch.lock"
flock -n 9 || { echo "one qualification or train job already active"; exit 1; }
case "${1:-}" in
  qualify)
    python3 -m pytest -q tests/test_acer_slot.py
    python3 -m shifted_attention.acer_qualification --normalization-mode slot_channel_time --device cuda --output "$ARTIFACTS/kernel-gpu.json"
    python3 -m torch.distributed.run --standalone --nproc-per-node=6 -m shifted_attention.acer_head_admission --output "$ARTIFACTS/heads"
    python3 -m torch.distributed.run --standalone --nproc-per-node=6 -m shifted_attention.acer_ddp_qualification --output "$ARTIFACTS/ddp.json"
    python3 -m torch.distributed.run --standalone --nproc-per-node=6 -m launch_acer.geometry --policy "$ARTIFACTS/geometry.json"
    python3 -m launch_acer.production probe --sha "$EXPECTED_SHA" --policy "$ARTIFACTS/geometry.json" --dataset "$CORPUS" --output "$ARTIFACTS/probe"
    python3 -m torch.distributed.run --standalone --nproc-per-node=6 -m launch_acer.validation_timing --dataset "$CORPUS" --policy "$ARTIFACTS/geometry.json" --output "$ARTIFACTS/validation-timing.json" ;;
  train|resume)
    python3 -m launch_acer.production "$1" --sha "$EXPECTED_SHA" --policy "$ARTIFACTS/geometry.json" --dataset "$CORPUS" --output "$ARTIFACTS/checkpoints/seed-17" --receipt "$ARTIFACTS/probe/throughput.json" ;;
  *) echo 'Use qualify, then train (or resume)' >&2; exit 2 ;;
esac
