"""Stratified random sample of LV grids for the cross-grid comparison.

Each of the 9 categories (Alps / Jura / Midlands x Rural / Periurban / Urban) contributes --per-cat grids, drawn
at random (--seed) among grids that
  - have between --min-loads and --max-loads loads (keeps runs cheap while leaving enough loads to meter half),
  - have at least --min-pmu non-root PMUs at the chosen PMU level,
  - have a load-profile file,
  - are consistent with residential occupancy (assign_loads): one EKZ household per building does not already
    exceed the grid's design peak (about 10% of LV grids fail, mostly rural ones with near-empty buildings).
The grids of the first study (results6-jnlr) are excluded, so the sample is new. Output: one grid id per line.

usage: python select_grids.py [--per-cat 3] [--out grids_strat.txt]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import assign_loads as al

EXT = Path(__file__).resolve().parent.parent
FIRST = {"LV__Alps-Periurban__5238-11_1_3_grid", "LV__Jura-Urban__6421-119_0_3_grid",
         "LV__Midlands-Urban__351-277_0_6_grid", "LV__Midlands-Rural__980-3_0_3_grid"}

ap = argparse.ArgumentParser()
ap.add_argument("--per-cat", type=int, default=3)
ap.add_argument("--min-loads", type=int, default=15)
ap.add_argument("--max-loads", type=int, default=45)
ap.add_argument("--min-pmu", type=int, default=2)
ap.add_argument("--pmu-level", default="20%")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default="grids_strat.txt")
a = ap.parse_args()

idx = pd.read_csv(EXT / "data" / "grid_topology" / "index.csv")
idx = idx[(idx.voltage_level == "LV") & idx.n_load.between(a.min_loads, a.max_loads)].copy()
idx["grid"] = idx.folder.str.replace("/", "__")
idx = idx[~idx.grid.isin(FIRST)]


def n_pmu(folder):
    p = EXT / "data" / "grid_topology" / folder / "pmu_penetration_selection.csv"
    if not p.exists():
        return 0
    s = pd.read_csv(p)
    return int(((s.penetration_level == a.pmu_level) & ~s.is_feeder_root.astype(bool)).sum())


idx = idx[[(EXT / "data" / "load_power" / f).with_suffix(".csv").exists() for f in idx.folder]]
idx["n_pmu"] = [n_pmu(f) for f in idx.folder]
idx = idx[idx.n_pmu >= a.min_pmu]
nom = [pd.read_csv(EXT / "data" / "grid_topology" / f / "loads.csv").p_mw * 1e3 for f in idx.folder]
idx["design_kw"] = [x.sum() for x in nom]
idx["hh_per_load"] = [al.households_for(x.sum()) / len(x) for x in nom]
n0 = len(idx)
idx = idx[[al.peak_of(len(x)) <= x.sum() for x in nom]]
print(f"consistency filter: {len(idx)} of {n0} eligible grids kept")

rng = np.random.default_rng(a.seed)
pick = []
for cat, d in sorted(idx.groupby("category")):
    d = d.sort_values("grid")
    pick.append(d.iloc[np.sort(rng.choice(len(d), min(a.per_cat, len(d)), replace=False))])
pick = pd.concat(pick)
print(pick[["grid", "size_tier", "n_bus", "n_load", "n_pmu", "design_kw", "hh_per_load"]].round(1).to_string(index=False))
print(f"\n{len(pick)} grids; eligible per category: {idx.groupby('category').size().to_dict()}")
(Path(__file__).resolve().parent / a.out).write_text("\n".join(pick.grid) + "\n")
