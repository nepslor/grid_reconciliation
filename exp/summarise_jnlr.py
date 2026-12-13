"""Summarise run_jnlr.py / run_pobs.py results: per-arm means and bootstrap CIs over test days.

usage: python summarise_jnlr.py RESULTS_DIR [--bases B2 R3a R3e]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("results")
ap.add_argument("--bases", nargs="+", default=["B2", "R3a", "R3e"])
ap.add_argument("--n-boot", type=int, default=5000)
a = ap.parse_args()
R = Path(a.results)

V = ["crps_v", "crps_pmu", "crps_other", "es_v", "rmse_v", "ql01", "ql05", "ql95", "ql99"]   # x1e4 pu
CIM = ["crps_v", "crps_pmu", "crps_other", "es_v", "vs_v", "ql01", "ql99", "brier", "brier_over"]

lines = []
for p in sorted(R.glob("LV__*.parquet")):
    df = pd.read_parquet(p)
    df = df.assign(brier=(df.p_event - df.event) ** 2, brier_over=(df.p_over - df.over) ** 2)
    arms = list(dict.fromkeys(df.arm))
    agg = df.groupby("arm")[V + ["vs_v", "cov50", "cov90", "brier", "brier_over", "infeasible"]].mean().loc[arms]
    agg[V] *= 1e4
    agg["vs_v"] *= 1e3
    n_days = df.day.nunique()
    lines.append(f"\n## {p.stem}\n\n{n_days} test days; under-voltage rate {df.event.mean():.3f}, "
                 f"over-voltage rate {df.over.mean():.3f}. Voltage scores in 1e-4 pu, VS x1e3.\n")
    lines.append(agg.round(4).to_markdown())
    daily = df.groupby(["arm", "day"])[CIM].mean()
    rng = np.random.default_rng(0)
    for base in [b for b in a.bases if b in arms]:
        rows = {}
        for arm in arms:
            if arm == base:
                continue
            d = (daily.loc[arm] - daily.loc[base]) / daily.loc[base].mean()
            row = {}
            for c in CIM:
                x = d[c].to_numpy()
                if not np.isfinite(x).all():
                    row[c] = "n/a"
                    continue
                bs = rng.choice(x, (a.n_boot, len(x))).mean(1)
                lo, hi = np.quantile(bs, [0.025, 0.975])
                star = "*" if (lo > 0 or hi < 0) else ""
                row[c] = f"{100*x.mean():+.1f}{star} [{100*lo:+.1f},{100*hi:+.1f}]"
            rows[arm] = row
        lines.append(f"\nRelative to {base} (% of {base} mean; mean daily difference, 95% bootstrap CI over days; "
                     f"* = CI excludes 0; negative = better):\n")
        lines.append(pd.DataFrame(rows).T.to_markdown())

txt = "\n".join(lines)
(R / "summary.md").write_text(txt)
print(txt)
