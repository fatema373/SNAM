#!/bin/zsh
# Our model (event-stream Partner-Choice Temporal Graph Neural Network) and its feature-only control on the public
# benchmarks: historical-negative weight 0 / 0.5 / 1, seeds 0-2, 5 runs at a time on one CPU thread each.
# Feature caches are built first (one process per dataset and seed), then every configuration; finished runs skip.
# Every job line has exactly six fields and no trailing blank (BSD xargs -L joins lines that end in a blank).
cd "$(dirname "$0")/../../.."
mkdir -p results/analysis/benchmarks/logs
for d in wikipedia UNtrade UNvote reddit lastfm; do for s in 0 1 2; do echo "$d $s"; done; done | \
  xargs -P 5 -L 1 zsh -c 'uv run --extra temporal python -m src.stream_partner --dataset $1 --seed $2 --prepare \
    --threads 1 > results/analysis/benchmarks/logs/prepare_$1_$2.log 2>&1' _
for d in wikipedia UNtrade UNvote reddit lastfm; do
  case $d in wikipedia|UNtrade) e=20; p=5;; *) e=10; p=3;; esac
  for s in 0 1 2; do for h in 1 0.5 0; do for c in graph control; do echo "$d $s $h $e $p $c"; done; done; done
done | xargs -P 5 -L 1 zsh -c '
  case $3 in 1) tag=h10;; 0.5) tag=h05;; 0) tag=h00;; esac
  if [ "$6" = control ]; then name=control_$tag; flag=--control; else name=partner_$tag; flag=; fi
  [ -f results/analysis/benchmarks/$1/${name}_seed$2.json ] && exit 0
  uv run --extra temporal python -m src.stream_partner --dataset $1 --seed $2 --hard $3 --epochs $4 --patience $5 \
    ${=flag} --threads 1 > results/analysis/benchmarks/logs/${name}_$1_seed$2.log 2>&1' _
