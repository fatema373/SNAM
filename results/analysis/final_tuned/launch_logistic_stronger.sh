#!/bin/zsh
# Logistic Regression C = 0.0001 extension; starts after the first supplement finishes.
cd "$(dirname "$0")/../../.."
export PYTHONPATH=.
while pgrep -f launch_logistic.sh > /dev/null; do sleep 30; done
for year in 2015 2020 2025; do
  for seed in 42 43 44; do
    .venv/bin/python -m src.final_tuned_logistic --stronger --year $year --seed $seed \
      > results/analysis/final_tuned/run_logistic_stronger_${year}_seed${seed}.log 2>&1 &
  done
  wait
done
