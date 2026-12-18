"""Ablation over PV penetration and observability (pseudo-article, "Planned ablation study").

79 configurations, each run on every grid of the list with run_jnlr.py:
  matrix      PV {0,25,50,75,100}% of buildings x metered {25,50,75}% of loads
              x voltage {none, pmu (|V| and angle), pmu_mag (|V|), sm (smart-meter |V|), sm_noisy (0.5% gain error)}
              = 75, named pv<PV>-m<metered>-<voltage>, e.g. pv00-m25-sm
  noise axis  sm_noisy at 50% PV and 50% metered with a smart-meter gain error (maximum, read as 3 sigma) of
              0.1, 0.2, 1 and 2%; with sm (0%) and sm_noisy (0.5%, the default) it spans 0-2%.
              0.1% and 0.5% are the IEC 61000-4-30 class A and S voltage limits (from memory)
  realizations every sm_noisy configuration runs --reps independent draws of the meters' gain errors (default 3),
              in <config>-r<i>/; the summary averages them per grid and day
Arms B1, B2, B2i, R3a, R3b, R3c, R3o (R3e is left out: it matched R3a at the highest cost). R3c trains on |V| at
every bus, R3o only on the observed readings (run_jnlr.py).
PV levels and metered loads are nested (build_summer2.py, run_pobs.setup); voltage sources: run_pobs.py.

usage:
  python run_ablation.py list                                    # print the configurations
  python run_ablation.py build grids_strat.txt                   # data-abl-pv{00,25,50,75,100}/ (~10 s per grid)
  python run_ablation.py run grids_strat.txt --workers 8 --threads 4 [-- extra run_jnlr.py args]
  python run_ablation.py run ... --only pv00-m50-pmu,pv50-m25-sm   # a subset of configurations
  python run_ablation.py run ... --reps 5                          # more gain-error realizations
Results: <out>/<config>/<grid>.parquet, or <out>/<config>-r<i>/<grid>.parquet for the realizations of sm_noisy
configurations (default out results9-abl), one log per run next to it. Resumable: finished runs are skipped. Runs
start with the first realization, then the largest grids, all configurations of a grid together.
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
SM_ACC = 0.5  # % maximum gain error of sm_noisy (run_jnlr default)
ACC = [0.1, 0.2, 1, 2]  # % gain errors of the noise axis, besides 0 (sm) and SM_ACC (sm_noisy)
REPS = 3  # gain-error realizations per sm_noisy configuration
ARMS = "B1,B2,B2i,R3a,R3b,R3c,R3o"
DEFAULTS = ["--samples", "200", "--steps", "1000"]  # as results8-strat


def data_dir(pv):
    return f"data-abl-pv{pv:02d}"


def cfg(p, m, v):
    return f"pv{p:02d}-m{m}-{v}"


def rep_dirs(R, k, v):
    """Result folders of configuration k (voltage source v) under R: the realizations for sm_noisy, else k."""
    if v != "sm_noisy":
        return [R / k] if (R / k).is_dir() else []
    rep = lambda d: d.name[len(k) + 2:]
    return sorted((d for d in R.glob(f"{k}-r*") if rep(d).isdigit()), key=lambda d: int(rep(d)))


def configs():
    """name -> (PV %, metered %, voltage source, smart-meter gain error % or None): the matrix, then the noise axis."""
    c = {cfg(p, m, v): (p, m, v, SM_ACC if v == "sm_noisy" else None) for p in PV for m in METER for v in VOLT}
    c.update({f"pv50-m50-sm_noisy-acc{a:g}": (50, 50, "sm_noisy", a) for a in ACC})
    return c


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["list", "build", "run"])
    ap.add_argument("grid_list", nargs="?")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) // 4))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default="results9-abl")
    ap.add_argument("--only", default=None, help="comma-separated configuration names")
    ap.add_argument("--reps", type=int, default=REPS, help="gain-error realizations per sm_noisy configuration")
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
        for k, (p, m, v, e) in C.items():
            print(f"{k:28s} PV {p:3d}%  metered {m}%  voltage {v}"
                  + (f", gain error {e:g}%, {a.reps} realizations" if e is not None else ""))
        sys.exit(0)
    grids = [g for g in Path(a.grid_list).read_text().split() if g]
    if a.cmd == "build":
        for p in sorted({c[0] for c in C.values()}):
            out = HERE.parent / data_dir(p)
            todo = [g for g in grids if not (out / f"{g}.npz").exists()]
            print(f"{data_dir(p)}: {len(grids) - len(todo)} built, {len(todo)} to build", flush=True)
            if todo:
                subprocess.run([a.python, "-W", "ignore", str(HERE / "build_summer2.py"), *todo, "--pen", str(p / 100),
                                "--out", data_dir(p)], cwd=HERE, check=True)
        sys.exit(0)
    n_load = grid_sizes()
    jobs = [(r or 0, f"{k}{'' if r is None else f'-r{r}'} {g}", HERE / a.out / (k if r is None else f"{k}-r{r}"), g,
             ["--data", data_dir(p), "--meter-frac", str(m / 100), "--voltage", v, "--arms", ARMS]
             + (["--sm-acc", str(e / 100), "--sm-rep", str(r)] if e is not None else []) + DEFAULTS + rest)
            for g in sorted(grids, key=lambda g: -n_load.get(g, 0)) for k, (p, m, v, e) in C.items()
            for r in (range(a.reps) if e is not None else [None])]
    jobs = [j[1:] for j in sorted(jobs, key=lambda j: j[0])]  # stable: first realization first
    missing = sorted({data_dir(c[0]) for c in C.values() if not (HERE.parent / data_dir(c[0])).is_dir()})
    assert not missing, f"missing data folders {missing}: run `python run_ablation.py build {a.grid_list}` first"
    sys.exit(1 if pool(jobs, a.workers, a.threads, a.python) else 0)
