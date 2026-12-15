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


def grid_sizes():
    return pd.read_csv(HERE.parent / "data" / "grid_topology" / "index.csv").assign(
        grid=lambda d: d.folder.str.replace("/", "__")).set_index("grid").n_load


def pool(jobs, workers, threads, python=sys.executable):
    """Run jobs = [(label, out_dir, grid, run_jnlr args)] on `workers` processes; skip those already done.

    Each job runs run_jnlr.py <grid> --out <out_dir> <args>, logs to <out_dir>/log_<grid>.txt and is done when
    <out_dir>/<grid>.parquet exists. Jobs start in the given order. Returns the labels of failed jobs.
    """
    todo = [j for j in jobs if not (Path(j[1]) / f"{j[2]}.parquet").exists()]
    print(f"{len(jobs)} runs, {len(jobs) - len(todo)} done, {len(todo)} to run on {workers} workers "
          f"x {threads} threads", flush=True)
    pin = shutil.which("taskset") is not None and workers * threads <= (os.cpu_count() or 1)
    running, free, t0, failed = {}, list(range(workers)), time.time(), []
    while todo or running:
        while todo and free:
            slot, (label, out, g, args) = free.pop(0), todo.pop(0)
            Path(out).mkdir(parents=True, exist_ok=True)
            env = dict(os.environ, OMP_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS=str(threads),
                       MKL_NUM_THREADS=str(threads), PYTHONUNBUFFERED="1")
            cmd = [python, "-W", "ignore", str(HERE / "run_jnlr.py"), g, "--out", str(out)] + list(args)
            if pin:
                c0 = slot * threads
                cmd = ["taskset", "-c", f"{c0}-{c0 + threads - 1}"] + cmd
            log = open(Path(out) / f"log_{g}.txt", "w")
            p = subprocess.Popen(cmd, cwd=HERE, env=env, stdout=log, stderr=subprocess.STDOUT)
            running[p] = (slot, label, out, g, log, time.time())
        time.sleep(5)
        for p in [p for p in running if p.poll() is not None]:
            slot, label, out, g, log, ts = running.pop(p)
            log.close()
            free.append(slot)
            status = "ok" if p.returncode == 0 else f"FAILED ({p.returncode}), see {Path(out) / f'log_{g}.txt'}"
            if p.returncode:
                failed.append(label)
            print(f"[{(time.time() - t0) / 60:6.1f} min] {label}: {status} in {(time.time() - ts) / 60:.1f} min, "
                  f"{len(todo)} queued, {len(running)} running", flush=True)
    print(f"finished in {(time.time() - t0) / 3600:.1f} h; {len(failed)} failed" + (f": {failed}" if failed else ""),
          flush=True)
    return failed


if __name__ == "__main__":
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
    n_load = grid_sizes()
    grids = sorted(grids, key=lambda g: -n_load.get(g, 0))
    sys.exit(1 if pool([(g, HERE / a.out, g, rest) for g in grids], a.workers, a.threads, a.python) else 0)
