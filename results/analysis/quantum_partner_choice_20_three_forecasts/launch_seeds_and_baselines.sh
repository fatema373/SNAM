#!/bin/zsh
# Seeds 43-44 for the quantum and classical twins, plus matched 20-feature baselines (feature-only control,
# Joint Logistic Regression) for seeds 42-44, on the 2015, 2020 and 2025 forecasts. At most 6 jobs at a time.
cd "$(dirname "$0")/../../.."
export PYTHONPATH=. PYTHONHASHSEED=0 QUANTUM_DEVICE=cpu
O=results/analysis/quantum_partner_choice_20_three_forecasts
J=$O/jobs; rm -rf $J; mkdir -p $J
i=0
for year in 2015 2020 2025; do for seed in 42 43 44; do
  mkdir -p $O/$year/baselines; i=$((i+1))
  echo ".venv/bin/python -m src.matched20_baselines --year $year --seed $seed --out $O/$year/baselines > $O/$year/baselines/seed$seed.log 2>&1" > $J/$(printf %02d $i).sh
done; done
for seed in 43 44; do for year in 2015 2020 2025; do for model in quantum classical; do
  i=$((i+1))
  echo ".venv/bin/python -m src.quantum_compact_merger_trial --model $model --seed $seed --epochs 5 --threads 2 --year $year --out $O/$year > $O/$year/${model}_seed$seed.log 2>&1" > $J/$(printf %02d $i).sh
done; done; done
ls $J/*.sh | xargs -P 6 -n 1 zsh
