#!/usr/bin/env bash
# Usage: ./run_all.sh [extra run_jnlr.py args]     e.g. ./run_all.sh --samples 200 --steps 1000
# Runs the four grids in parallel, one process each; logs and parquet files go to exp/results6-jnlr/.
# Threads per process: set THREADS (default: cores / 4).
set -euo pipefail
cd "$(dirname "$0")/../exp"
NC=$(getconf _NPROCESSORS_ONLN); THREADS=${THREADS:-$(( NC / 4 > 0 ? NC / 4 : 1 ))}
export OMP_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=$THREADS"
PY=${PY:-../.venv/bin/python}
mkdir -p results6-jnlr
for g in LV__Alps-Periurban__5238-11_1_3_grid LV__Jura-Urban__6421-119_0_3_grid \
         LV__Midlands-Urban__351-277_0_6_grid LV__Midlands-Rural__980-3_0_3_grid; do
  nohup "$PY" -W ignore run_jnlr.py "$g" "$@" > "results6-jnlr/log_$g.txt" 2>&1 &
done
wait
"$PY" -W ignore summarise.py results6-jnlr > /dev/null 2>&1 || true
tail -qn 1 results6-jnlr/log_*.txt
