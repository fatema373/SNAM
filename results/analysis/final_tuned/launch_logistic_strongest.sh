#!/bin/zsh
# Logistic Regression C = 1e-5, 1e-6 extension (validation AP was still rising at C = 0.0001).
cd "$(dirname "$0")/../../.."
export PYTHONPATH=.
for year in 2015 2020 2025; do
  for seed in 42 43 44; do
    .venv/bin/python -m src.final_tuned_logistic --strongest --year $year --seed $seed \
      > results/analysis/final_tuned/run_logistic_strongest_${year}_seed${seed}.log 2>&1 &
  done
  wait
done
