#!/bin/zsh
# Supplementary Joint Logistic Regression settings (C = 0.001, 0.01); one forecast at a time, seeds in parallel.
cd "$(dirname "$0")/../../.."
export PYTHONPATH=.
for year in 2015 2020 2025; do
  for seed in 42 43 44; do
    .venv/bin/python -m src.final_tuned_logistic --year $year --seed $seed \
      > results/analysis/final_tuned/run_logistic_${year}_seed${seed}.log 2>&1 &
  done
  wait
done
