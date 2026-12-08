#!/bin/zsh
# Quantum partner-choice: every forecast (2015, 2020, 2025) x seed (42, 43, 44) as its own single-thread CPU process.
cd "$(dirname "$0")/../../.."
export PYTHONPATH=. DYLD_LIBRARY_PATH=.venv/lib/python3.12/site-packages/torch/lib
for year in 2025 2020 2015; do
  for seed in 42 43 44; do
    .venv/bin/python -m src.quantum_partner_choice --year $year --seed $seed --threads 1 \
      > results/analysis/quantum_partner_choice/run_${year}_seed${seed}.log 2>&1 &
  done
done
wait
