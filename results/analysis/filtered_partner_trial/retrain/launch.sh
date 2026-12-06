#!/bin/zsh
# Retrain all 9 runs (2015/2020/2025 x seeds 42-44) with identical settings into this folder; the first set is kept untouched.
cd "$(dirname "$0")/../../../.."
out=results/analysis/filtered_partner_trial/retrain
for y in 2025 2020 2015; do for s in 42 43 44; do echo "$y $s"; done; done | \
  xargs -n2 -P3 sh -c 'mkdir -p '$out'/$0; OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --extra temporal --with lightgbm==4.7.0 python -u -m src.filtered_partner_trial --year $0 --seed $1 --out '$out'/$0 > '$out'/logs/$0_seed$1.log 2>&1'
echo done > $out/logs/all.done
