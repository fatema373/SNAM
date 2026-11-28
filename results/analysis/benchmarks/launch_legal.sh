#!/bin/zsh
# German legal citations (OLD201k): our model on every cut-off, seeds 0-2, three runs at a time on two threads each.
# Finished runs (JSON present) and runs already in progress are skipped.
cd "$(dirname "$0")/../../.."
for s in 0 1 2; do for c in 0.2 0.4 0.6 0.8; do echo "$c $s"; done; done | xargs -P 3 -L 1 zsh -c '
  tag=$(python3 -c "print(int(round(100*$1)))")
  [ -f results/analysis/benchmarks/legal/cutoff${tag}_seed$2.json ] && exit 0
  pgrep -f "legal_citation_benchmark --cutoff $1 --seed $2 " >/dev/null && exit 0
  uv run --extra temporal python -m src.legal_citation_benchmark --cutoff $1 --seed $2 --threads 2 \
    > results/analysis/benchmarks/logs/legal_cutoff${tag}_seed$2.log 2>&1' _
