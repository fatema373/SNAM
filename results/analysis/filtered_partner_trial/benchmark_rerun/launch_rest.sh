#!/bin/zsh
cd "$(dirname "$0")/../../../.."
export PYTHONHASHSEED=0 QUANTUM_DEVICE=cpu
out=results/analysis/filtered_partner_trial/benchmark_rerun
{ for d in UNtrade wikipedia lastfm reddit; do echo "stream $d"; done; for c in 0.2 0.4 0.6; do echo "legal $c"; done; } | \
xargs -n2 -P3 sh -c 'if [ "$0" = stream ]; then uv run --extra temporal python -m src.compact_stream_benchmark --dataset $1 --model classical --out '$out' > '$out'/logs/$1.log 2>&1; else uv run --extra temporal python -m src.compact_legal_benchmark --cutoff $1 --model classical --out '$out'/OLD201k > '$out'/logs/old201k_$1.log 2>&1; fi'
echo done > $out/logs/rest.done
