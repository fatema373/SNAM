#!/bin/zsh
# Start the full-size DyGFormer merger reruns once the Apple GPU has finished the public-benchmark DyGFormer queue
# (no DyGFormer benchmark process and no DyGFormer xargs queue for 3 checks in a row, 2 minutes apart).
# Runs go one seed per forecast first (2020, 2025, 2015 with seed 42, then 43, then 44); each is saved when done,
# and finished runs are skipped, so the script can simply be started again after an interruption.
cd "$(dirname "$0")/../../.."
free=0
while [ $free -lt 3 ]; do
  if pgrep -f "stream_models --model dygformer" >/dev/null || pgrep -f "xargs -P 2 -L 1" >/dev/null; then free=0; else free=$((free + 1)); fi
  sleep 120
done
echo "GPU free at $(date); starting"
PYTORCH_ENABLE_MPS_FALLBACK=1 uv run --extra temporal python -m src.merger_dygformer_fullsize --device mps --threads 2
echo "finished at $(date)"
