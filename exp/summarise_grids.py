"""Cross-grid summary of run_jnlr.py results (one parquet per grid).

Per grid: mean voltage CRPS of each arm and the relative gain of each comparison (mean daily difference / base mean).
Across grids: mean and median gain, 95% bootstrap CI over grids, number of grids improved and a two-sided sign test,
the same by grid type (Rural / Periurban / Urban) and region, and Spearman correlations of the gain with grid
features. The statistics are given for all grids and again for grids whose |V| range over the summer is at least
--min-vrange pu (where voltage forecasting matters most; in small, lightly loaded grids voltages barely move).

usage: python summarise_grids.py results8-strat [--data data-summer3]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, spearmanr

ap = argparse.ArgumentParser()
ap.add_argument("results")
ap.add_argument("--data", default="data-summer3")
ap.add_argument("--min-vrange", type=float, default=0.02)
ap.add_argument("--pmu-level", default="20%")
a = ap.parse_args()
R = Path(a.results)
EXT = Path(__file__).resolve().parent.parent
COMP = [("R3a", "B2"), ("R3e", "R3a"), ("R3c", "R3a"), ("R3c", "B2")]

idx = pd.read_csv(EXT / "data" / "grid_topology" / "index.csv").assign(
    grid=lambda d: d.folder.str.replace("/", "__")).set_index("grid")
rows = []
for p in sorted(R.glob("LV__*.parquet")):
    g = p.stem
    df = pd.read_parquet(p)
    daily = df.groupby(["arm", "day"]).crps_v.mean()
    arms = list(dict.fromkeys(df.arm))
    r = dict(grid=g, region=g.split("__")[1].split("-")[0], type=g.split("__")[1].split("-")[1],
             n_load=idx.n_load[g], n_bus=idx.n_bus[g], n_days=df.day.nunique())
    sel = pd.read_csv(EXT / "data" / "grid_topology" / Path(*g.split("__")) / "pmu_penetration_selection.csv")
    r["n_pmu"] = int(((sel.penetration_level == a.pmu_level) & ~sel.is_feeder_root.astype(bool)).sum())
    d = np.load(EXT / a.data / f"{g}.npz")
    vm = d["vm"][:, 1:]
    r["v_sd"] = float(vm.std())
    r["v_range"] = float(vm.max() - vm.min())
    info = pd.read_csv(EXT / a.data / f"{g}_loads.csv")
    r["kwp_per_peak_kw"] = float(info.kwp.sum() / (d["load_P"].sum(1).max() * 1e3))
    for arm in arms:
        r[arm] = 1e4 * df[df.arm == arm].crps_v.mean()
    for x, b in COMP:
        if x in arms and b in arms:
            r[f"{x} vs {b}"] = 100 * ((daily[x] - daily[b]) / daily[b].mean()).mean()
    rows.append(r)

T = pd.DataFrame(rows).set_index("grid")
gain_cols = [c for c in T if " vs " in c]
big = T.v_range >= a.min_vrange
lines = [f"# Cross-grid summary: {len(T)} grids in {R.name}\n",
         f"Voltage CRPS in 1e-4 pu; gains in % of the base arm (negative = better). "
         f"{big.sum()} of {len(T)} grids have a |V| range of at least {a.min_vrange} pu.\n",
         "## Per grid\n",
         T.drop(columns=["n_days"]).round(3).to_markdown(), ""]

rng = np.random.default_rng(0)


def stats(X):
    out = {}
    for c in gain_cols:
        x = X[c].dropna().to_numpy()
        if len(x) == 0:
            continue
        bs = rng.choice(x, (5000, len(x))).mean(1)
        k = int((x < 0).sum())
        out[c] = {"n": len(x), "mean": f"{x.mean():+.1f}", "95% CI (grids)": f"[{np.quantile(bs, .025):+.1f}, {np.quantile(bs, .975):+.1f}]",
                  "median": f"{np.median(x):+.1f}", "improved": f"{k}/{len(x)}",
                  "sign test p": f"{binomtest(k, len(x)).pvalue:.3g}"}
    return pd.DataFrame(out).T


lines += ["## Across all grids\n", stats(T).to_markdown(), "",
          f"## Across grids with |V| range >= {a.min_vrange} pu\n", stats(T[big]).to_markdown() if big.sum() else "none", ""]
S = T
for by in ["type", "region"]:
    lines.append(f"## By {by} (mean gain, % ; n grids)\n")
    lines.append(S.groupby(by)[gain_cols].agg(lambda x: f"{x.mean():+.1f} (n={x.count()})").to_markdown())
    lines.append("")
feats = ["n_load", "n_bus", "n_pmu", "v_sd", "kwp_per_peak_kw"]
cor = {c: {f: "{:+.2f} (p={:.2g})".format(*spearmanr(S[f], S[c], nan_policy="omit")) for f in feats} for c in gain_cols}
lines += ["## Spearman correlation of gain with grid features\n", pd.DataFrame(cor).to_markdown(), ""]

txt = "\n".join(lines)
(R / "summary_grids.md").write_text(txt)
T.to_csv(R / "per_grid.csv")
print(txt)
