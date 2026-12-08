#!/bin/zsh
# Seeds 1 and 2 of the 20-feature quick screen (seed 0 is results/analysis/compact_transfer_quick), classical and
# quantum, same epochs, batches and negatives. Finished runs are skipped, so the script can be restarted.
cd "$(dirname "$0")/../../.."
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 QUANTUM_DEVICE=cpu
export OUT=results/analysis/proposed_architecture/other_datasets
mkdir -p $OUT/logs
run='uv run --extra temporal python -u -m'
export run

# Training caches depend on the seed; build them first, one dataset at a time.
for d in wikipedia UNtrade UNvote lastfm reddit; do
  for s in 1 2; do
    ${=run} src.compact_stream_benchmark --dataset $d --seed $s --prepare --out $OUT > $OUT/logs/${d}_prepare_seed$s.log 2>&1 || echo "FAILED prepare $d $s"
  done
done

stream='[ -f $OUT/$0/${1}_seed$2.json ] && exit 0
${=run} src.compact_stream_benchmark --dataset $0 --model $1 --seed $2 --out $OUT > $OUT/logs/${0}_${1}_seed$2.log 2>&1 || echo "FAILED $0 $1 $2"'
for d in wikipedia UNtrade UNvote lastfm; do for m in classical quantum; do for s in 1 2; do echo "$d $m $s"; done; done; done | xargs -n3 -P4 zsh -c "$stream"
# Reddit: the quantum run uses the Apple GPU, as in the seed 0 screen.
for s in 1 2; do echo "reddit classical $s"; done | xargs -n3 -P2 zsh -c "$stream"
for s in 1 2; do echo "reddit quantum $s"; done | QUANTUM_DEVICE=mps xargs -n3 -P2 zsh -c "$stream"

# OLD201k, the large legal-citation graph: four date cut-offs, five test draws each.
legal='${=run} src.compact_legal_benchmark --model $0 --cutoff $1 --seed $2 --out $OUT/OLD201k > $OUT/logs/OLD201k_${0}_${1}_seed$2.log 2>&1 || echo "FAILED OLD201k $0 $1 $2"'
for s in 1 2; do for c in 0.2 0.4 0.6 0.8; do for m in classical quantum; do echo "$m $c $s"; done; done; done | xargs -n3 -P3 zsh -c "$legal"
echo "other dataset runs finished"
