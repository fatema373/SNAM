#!/bin/zsh
# Quantum and classical Partner-Choice Temporal Graph Neural Network, 20 features, seed 42, 5 epochs.
# Each forecast retrains on target years 1998..(forecast-2); cutoff chosen on forecast-1; all three forecasts rerun with this code.
cd "$(dirname "$0")/../../.."
export PYTHONPATH=. PYTHONHASHSEED=0 QUANTUM_DEVICE=cpu
O=results/analysis/quantum_partner_choice_20_three_forecasts
for year in 2015 2020 2025; do
  for model in classical quantum; do
    mkdir -p $O/$year
    .venv/bin/python -m src.quantum_compact_merger_trial --model $model --seed 42 --epochs 5 --threads 2 \
      --year $year --out $O/$year > $O/$year/$model.log 2>&1 &
  done
done
wait
