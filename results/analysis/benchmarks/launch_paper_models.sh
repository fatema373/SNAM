#!/bin/zsh
# Paper methods on the public benchmarks under the DyGLib protocol (see PROTOCOL.md).
# Temporal Graph Network on the CPU (4 at a time, 2 threads each); DyGFormer on the Apple GPU (2 at a time).
# Finished runs (existing JSON) are skipped, so the script can be re-run.
cd "$(dirname "$0")/../../.."
mkdir -p results/analysis/benchmarks/logs
jobs_for() {  # model device -> "model device dataset seed epochs patience"
  for d in wikipedia UNtrade UNvote reddit lastfm; do
    for s in 0 1 2; do
      case $d in wikipedia|UNtrade) echo "$1 $2 $d $s 20 5";; *) echo "$1 $2 $d $s 10 3";; esac
    done
  done
}
runner='source results/analysis/benchmarks/launch_fn.sh; run "$@"'
jobs_for tgn cpu | xargs -P 4 -L 1 zsh -c "$runner" _ &
jobs_for dygformer mps | xargs -P 2 -L 1 zsh -c "$runner" _ &
wait
