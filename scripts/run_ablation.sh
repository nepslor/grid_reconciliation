#!/usr/bin/env bash
# Ablation study (exp/run_ablation.py): builds the PV data folders, runs the 79 configurations on the 27 grids
# of exp/grids_strat.txt (noisy smart meters in 3 realizations of the gain errors) and writes
# exp/results9-abl/summary.md and its figures.
# Usage: nohup ./scripts/run_ablation.sh [WORKERS] [THREADS] [run_jnlr.py args] > exp/run9-abl.log 2>&1 &
#   (default 8 x 4; runs use ~1 core and up to ~3-4 GB, so prefer THREADS=2 and WORKERS = min(cores / 2,
#   RAM in GB / 4); extra arguments go to every run, e.g. ./scripts/run_ablation.sh 16 2 --samples 100)
# Resumable: rerun after an interruption; data folders and finished runs are kept. Each run logs to
# exp/results9-abl/<config>/log_<grid>.txt (<config>-r<i>/ for the noisy-meter realizations).
set -euo pipefail
cd "$(dirname "$0")/../exp"
PY=${PY:-../.venv/bin/python}
WORKERS=${1:-8}
THREADS=${2:-4}
export PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=${XLA_PYTHON_CLIENT_PREALLOCATE:-false}
"$PY" -W ignore run_ablation.py build grids_strat.txt
status=0
"$PY" run_ablation.py run grids_strat.txt --workers "$WORKERS" --threads "$THREADS" --out results9-abl -- "${@:3}" \
  || status=$?
"$PY" -W ignore summarise_ablation.py results9-abl > /dev/null
echo "summary: exp/results9-abl/summary.md"
exit $status
