"""Run run_jnlr.py on many grids with a fixed number of parallel workers; resumable.

Each worker gets its own block of --threads cores (pinned with taskset on Linux, since XLA has no thread-count
flag and otherwise uses every core in every process). Grids whose parquet already exists are skipped, so an
interrupted run can simply be restarted. Larger grids are started first.

usage: python run_many.py grids_strat.txt --workers 8 --threads 4 --out results8-strat -- --samples 200 --steps 1000
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent

ap = argparse.ArgumentParser()
ap.add_argument("grid_list")
ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) // 4))
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--out", default="results8-strat")
ap.add_argument("--python", default=sys.executable)
argv = sys.argv[1:]
cut = argv.index("--") if "--" in argv else len(argv)
a = ap.parse_args(argv[:cut])
rest = argv[cut + 1:]  # arguments for run_jnlr.py

grids = [g for g in Path(a.grid_list).read_text().split() if g]
out = HERE / a.out
out.mkdir(exist_ok=True)
idx = pd.read_csv(HERE.parent / "data" / "grid_topology" / "index.csv").assign(
    grid=lambda d: d.folder.str.replace("/", "__")).set_index("grid")
todo = sorted((g for g in grids if not (out / f"{g}.parquet").exists()),
              key=lambda g: -idx.n_load.get(g, 0))
print(f"{len(grids)} grids, {len(grids) - len(todo)} done, {len(todo)} to run on {a.workers} workers "
      f"x {a.threads} threads", flush=True)
pin = shutil.which("taskset") is not None and a.workers * a.threads <= (os.cpu_count() or 1)

running, free, t0 = {}, list(range(a.workers)), time.time()
while todo or running:
    while todo and free:
        slot, g = free.pop(0), todo.pop(0)
        env = dict(os.environ, OMP_NUM_THREADS=str(a.threads), OPENBLAS_NUM_THREADS=str(a.threads),
                   MKL_NUM_THREADS=str(a.threads), PYTHONUNBUFFERED="1")
        cmd = [a.python, "-W", "ignore", str(HERE / "run_jnlr.py"), g, "--out", str(out)] + rest
        if pin:
            c0 = slot * a.threads
            cmd = ["taskset", "-c", f"{c0}-{c0 + a.threads - 1}"] + cmd
        log = open(out / f"log_{g}.txt", "w")
        running[subprocess.Popen(cmd, cwd=HERE, env=env, stdout=log, stderr=subprocess.STDOUT)] = (slot, g, log, time.time())
    time.sleep(5)
    for p in [p for p in running if p.poll() is not None]:
        slot, g, log, ts = running.pop(p)
        log.close()
        free.append(slot)
        status = "ok" if p.returncode == 0 else f"FAILED ({p.returncode}), see log_{g}.txt"
        print(f"[{(time.time() - t0) / 60:6.1f} min] {g}: {status} in {(time.time() - ts) / 60:.1f} min, "
              f"{len(todo)} queued, {len(running)} running", flush=True)
