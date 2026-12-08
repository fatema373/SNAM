#!/bin/zsh
# Remaining 7 of 9 runs (2015/2020/2025 x seeds 42-44); 2015-42 and 2020-43 were finished by Codex.
cd "$(dirname "$0")/../../.."
run() {
  y=$1; s=$2
  [ -f results/analysis/filtered_partner_trial/$y/filtered_seed$s.json ] && exit 0
  mkdir -p results/analysis/filtered_partner_trial/$y
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --extra temporal --with lightgbm==4.7.0 \
    python -u -m src.filtered_partner_trial --year $y --seed $s --out results/analysis/filtered_partner_trial/$y \
    > results/analysis/filtered_partner_trial/logs/${y}_seed$s.log 2>&1
}
export -f run 2>/dev/null
for y in 2025 2020 2015; do for s in 42 43 44; do echo "$y $s"; done; done | \
  xargs -n2 -P3 sh -c 'cd "$PWD"; [ -f results/analysis/filtered_partner_trial/$0/filtered_seed$1.json ] && exit 0; mkdir -p results/analysis/filtered_partner_trial/$0; OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --extra temporal --with lightgbm==4.7.0 python -u -m src.filtered_partner_trial --year $0 --seed $1 --out results/analysis/filtered_partner_trial/$0 > results/analysis/filtered_partner_trial/logs/${0}_seed$1.log 2>&1'
echo ALL_DONE > results/analysis/filtered_partner_trial/logs/launch_remaining.done
