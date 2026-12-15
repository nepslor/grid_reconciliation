"""Ablation over PV penetration and observability (pseudo-article, "Planned ablation study").

19 configurations, each run on every grid of the list with run_jnlr.py:
  PV axis             pv{0,25,50,75,100}, 50% metered, PMU |V| and angle (pmu)
  observability axis  metered {25,50,75}% x voltage {none, pmu, pmu_mag, sm, sm_noisy}, 50% PV
  (the base case pv50-m50-pmu belongs to both axes)
Arms B1, B2, B2i, R3a, R3b, R3c, R3o (R3e is left out: it matched R3a at the highest cost). R3c trains on |V| at
every bus, R3o only on the observed readings (run_jnlr.py).
PV levels and metered loads are nested (build_summer2.py, run_pobs.setup); voltage sources: run_pobs.py.

usage:
  python run_ablation.py list                                    # print the configurations
  python run_ablation.py build grids_strat.txt                   # data-abl-pv{00,25,50,75,100}/ (~10 s per grid)
  python run_ablation.py run grids_strat.txt --workers 8 --threads 4 [-- extra run_jnlr.py args]
  python run_ablation.py run ... --only pv00-m50-pmu,pv50-m25-sm   # a subset of configurations
Results: <out>/<config>/<grid>.parquet (default out results9-abl), one log per run next to it. Resumable:
finished (config, grid) runs are skipped. Runs start with the largest grids, all configurations of a grid together.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

from run_many import HERE, grid_sizes, pool

PV = [0, 25, 50, 75, 100]
METER = [25, 50, 75]
VOLT = ["none", "pmu", "pmu_mag", "sm", "sm_noisy"]
ARMS = "B1,B2,B2i,R3a,R3b,R3c,R3o"
DEFAULTS = ["--samples", "200", "--steps", "1000"]  # as results8-strat


def data_dir(pv):
    return f"data-abl-pv{pv:02d}"


def configs():
    """name -> (PV %, metered %, voltage source); PV axis first, then the observability cells."""
    c = {f"pv{p:02d}-m50-pmu": (p, 50, "pmu") for p in PV}
    c.update({f"pv50-m{m}-{v}": (50, m, v) for m in METER for v in VOLT})
    return c


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["list", "build", "run"])
    ap.add_argument("grid_list", nargs="?")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) // 4))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default="results9-abl")
    ap.add_argument("--only", default=None, help="comma-separated configuration names")
    ap.add_argument("--python", default=sys.executable)
    argv = sys.argv[1:]
    cut = argv.index("--") if "--" in argv else len(argv)
    a = ap.parse_args(argv[:cut])
    rest = argv[cut + 1:]
    C = configs()
    if a.only:
        unknown = set(a.only.split(",")) - set(C)
        assert not unknown, f"unknown configurations {unknown}"
        C = {k: v for k, v in C.items() if k in a.only.split(",")}
    if a.cmd == "list":
        for k, (p, m, v) in C.items():
            print(f"{k:22s} PV {p:3d}%  metered {m}%  voltage {v}")
        sys.exit(0)
    grids = [g for g in Path(a.grid_list).read_text().split() if g]
    if a.cmd == "build":
        for p in sorted({p for p, _, _ in C.values()}):
            out = HERE.parent / data_dir(p)
            todo = [g for g in grids if not (out / f"{g}.npz").exists()]
            print(f"{data_dir(p)}: {len(grids) - len(todo)} built, {len(todo)} to build", flush=True)
            if todo:
                subprocess.run([a.python, "-W", "ignore", str(HERE / "build_summer2.py"), *todo, "--pen", str(p / 100),
                                "--out", data_dir(p)], cwd=HERE, check=True)
        sys.exit(0)
    n_load = grid_sizes()
    jobs = [(f"{k} {g}", HERE / a.out / k, g,
             ["--data", data_dir(p), "--meter-frac", str(m / 100), "--voltage", v, "--arms", ARMS] + DEFAULTS + rest)
            for g in sorted(grids, key=lambda g: -n_load.get(g, 0)) for k, (p, m, v) in C.items()]
    missing = sorted({data_dir(p) for p, _, _ in C.values() if not (HERE.parent / data_dir(p)).is_dir()})
    assert not missing, f"missing data folders {missing}: run `python run_ablation.py build {a.grid_list}` first"
    sys.exit(1 if pool(jobs, a.workers, a.threads, a.python) else 0)
