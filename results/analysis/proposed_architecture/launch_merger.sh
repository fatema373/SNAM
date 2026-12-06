#!/bin/zsh
# EU merger runs of the quantum model without the legal-basis node (the classical twin is filtered_partner_trial).
# Finished runs are skipped, so the script can be restarted. Apple GPU, 3 runs at a time.
cd "$(dirname "$0")/../../.."
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export OUT=results/analysis/proposed_architecture/merger
mkdir -p $OUT/logs
jobs() {
  for v in "$@"; do for y in 2025 2020 2015; do for s in 42 43 44; do echo "$v $y $s"; done; done; done
}
one='[ -f $OUT/${0}_${1}_seed$2.json ] && exit 0
uv run --extra temporal --with lightgbm==4.7.0 python -u -m src.proposed_architecture --variant $0 --year $1 --seed $2 --out $OUT > $OUT/logs/${0}_${1}_seed$2.log 2>&1 || echo "FAILED $0 $1 $2"'
export QUANTUM_DEVICE=mps
jobs quantum_nolegal | xargs -n3 -P3 sh -c "$one"
echo "merger runs finished: $(ls $OUT/quantum_nolegal_*.json | wc -l) of 9"
