run() {  # model device dataset seed epochs patience
  [ -f results/analysis/benchmarks/$3/$1_seed$4.json ] && return
  PYTORCH_ENABLE_MPS_FALLBACK=1 uv run --extra temporal python -m src.stream_models --model $1 --device $2 \
    --dataset $3 --seed $4 --epochs $5 --patience $6 --threads 2 > results/analysis/benchmarks/logs/$1_$3_seed$4.log 2>&1
}
