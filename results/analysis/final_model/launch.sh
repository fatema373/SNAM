#!/bin/zsh
# Launches one process per forecast year and seed; waits for all.
cd "$(dirname "$0")/../../.."
for year in 2025 2020 2015; do
  for seed in 42 43 44; do
    .venv/bin/python -m src.final_model_trial --years $year --seeds $seed --threads 1 \
      > results/analysis/final_model/run_${year}_seed${seed}.log 2>&1 &
  done
done
wait
echo ALL DONE
