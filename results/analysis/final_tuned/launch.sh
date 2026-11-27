#!/bin/zsh
# Tuned final trial: every forecast year (2015, 2020, 2025) x seed (42, 43, 44) as its own single-thread CPU process.
# Each process fits every candidate configuration once, scores the validation year, then the test year with the
# validation thresholds frozen. Hyperparameters are selected per forecast afterwards from validation rows only.
cd "$(dirname "$0")/../../.."
export PYTHONPATH=.
for year in 2025 2020 2015; do
  for seed in 42 43 44; do
    .venv/bin/python -m src.final_tuned_trial --year $year --seed $seed --threads 1 \
      > results/analysis/final_tuned/run_${year}_seed${seed}.log 2>&1 &
  done
done
wait
