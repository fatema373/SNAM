#!/bin/zsh
# Quantum partner-choice model on the five public benchmarks: seeds 0-2, historical-negative weight = the one the
# classical partner model selected on validation (selected_settings.json), epochs/patience as for the paper methods.
# Eight runs at a time, one CPU thread each; finished runs are skipped.
cd "$(dirname "$0")/../../.."
export PYTHONPATH=. DYLD_LIBRARY_PATH=.venv/lib/python3.12/site-packages/torch/lib
mkdir -p results/analysis/benchmarks/logs
for d in lastfm reddit wikipedia UNtrade UNvote; do
  case $d in wikipedia|UNtrade) e=20; p=5;; *) e=10; p=3;; esac
  case $d in UNtrade) h=0.5; tag=h05;; UNvote|reddit) h=0; tag=h00;; *) h=1; tag=h10;; esac
  for s in 0 1 2; do echo "$d $s $h $e $p quantum_$tag"; done
done | xargs -P 8 -L 1 zsh -c '
  [ -f results/analysis/benchmarks/$1/$6_seed$2.json ] && exit 0
  .venv/bin/python -m src.quantum_stream_partner --dataset $1 --seed $2 --hard $3 --epochs $4 --patience $5 --threads 1 \
    > results/analysis/benchmarks/logs/$6_$1_seed$2.log 2>&1' _
