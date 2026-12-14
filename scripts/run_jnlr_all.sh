#!/usr/bin/env bash
# Usage: ./run_jnlr_all.sh [extra run_jnlr.py args]     e.g. ./run_jnlr_all.sh --samples 200 --steps 1000
# Runs the four grids in parallel, one process each; logs and parquet files go to exp/results6-jnlr/.
# Midlands-Rural gets half the available threads by default. The other grids share the rest.
# THREADS sets a common override. RURAL_THREADS overrides it for Midlands-Rural.
# XLA has no flag for its CPU thread count and uses every core in each process, so on Linux each process is
# pinned to its own block of cores with taskset (when available) to stop the four processes competing.
set -euo pipefail
cd "$(dirname "$0")/../exp"
PY=${PY:-../.venv/bin/python}
cpu_count=$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN)
rural_threads=${RURAL_THREADS:-${THREADS:-$(( (cpu_count + 1) / 2 ))}}
remaining=$((cpu_count - rural_threads))
other_threads=${THREADS:-$(( remaining >= 3 ? remaining / 3 : 1 ))}
# Let the four JAX workers share GPU memory as they need it.
export XLA_PYTHON_CLIENT_PREALLOCATE=${XLA_PYTHON_CLIENT_PREALLOCATE:-false}
mkdir -p results6-jnlr
first_core=0
for g in LV__Alps-Periurban__5238-11_1_3_grid LV__Jura-Urban__6421-119_0_3_grid \
         LV__Midlands-Urban__351-277_0_6_grid LV__Midlands-Rural__980-3_0_3_grid; do
  threads=$other_threads
  if [[ $g == LV__Midlands-Rural__* ]]; then
    threads=$rural_threads
  fi
  export OMP_NUM_THREADS=$threads OPENBLAS_NUM_THREADS=$threads MKL_NUM_THREADS=$threads
  pin=()
  if command -v taskset > /dev/null && (( first_core + threads <= cpu_count )); then
    pin=(taskset -c "$first_core-$((first_core + threads - 1))")
    first_core=$((first_core + threads))
  fi
  nohup ${pin[@]+"${pin[@]}"} "$PY" -W ignore run_jnlr.py "$g" --data data-summer2-scr42 "$@" > "results6-jnlr/log_$g.txt" 2>&1 &
done
wait
"$PY" -W ignore summarise_jnlr.py results6-jnlr > /dev/null 2>&1 || true
tail -qn 1 results6-jnlr/log_*.txt
