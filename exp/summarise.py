import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
LABEL = {"arm0": "0 Gauss indep", "arm1": "1 Gauss + cov", "arm0e": "0e emp indep", "arm2": "2 emp + copula",
         "arm1s": "1' Gauss sigma(x) + cov", "arm2q": "2' QR + copula", "arm2s": "2s conformal sigma(x) + copula",
         "arm2qc": "2'c QR centred + copula", "oracle": "oracle (test residuals)"}
dfs = {p.stem: pd.read_parquet(p) for p in sorted(R.glob("*.parquet"))}
ARMS = [a for a in LABEL if a in set(next(iter(dfs.values())).arm)]
BASES = [b for b in ["arm1", "arm1s"] if b in ARMS]
pits = {k: np.load(R / f"{k}_pit.npy") for k in dfs}

lines = []
for g, df in dfs.items():
    df = df.assign(brier=(df.p_event - df.event) ** 2)
    TAIL = [c for c in ["ql01", "ql05", "ql95", "ql99"] if c in df]
    if "over" in df:
        df = df.assign(brier_over=(df.p_over - df.over) ** 2)
        TAIL.append("brier_over")
    CIM = ["crps_v", "es_v", "vs_v", "brier"] + [c for c in ["ql01", "ql99", "brier_over"] if c in df]
    agg = df.groupby("arm").agg(
        crps_v=("crps_v", "mean"), es_v=("es_v", "mean"), vs_v=("vs_v", "mean"), rmse_v=("rmse_v", "mean"),
        cov50=("cov50", "mean"), cov90=("cov90", "mean"), brier=("brier", "mean"),
        crps_ptot=("crps_ptot", "mean"), crps_p=("crps_p", "mean"),
        cov90_ptot=("pit_ptot", lambda x: ((x > 0.05) & (x < 0.95)).mean()),
        **({"cov90_p": ("cov90_p", "mean")} if "cov90_p" in df else {}),
        **{c: (c, "mean") for c in TAIL},
        **({"infeasible": ("infeasible", "mean")} if "infeasible" in df else {}),
    ).loc[ARMS]
    # scale voltage scores to 1e-4 pu, power to kW
    for c in ["crps_v", "es_v", "rmse_v"] + [c for c in TAIL if c.startswith("ql")]:
        agg[c] *= 1e4
    agg["vs_v"] *= 1e3
    for c in ["crps_ptot", "crps_p"]:
        agg[c] *= 1e3
    daily = df.groupby(["arm", "day"])[CIM].mean()
    lines.append(f"\n### {g}  (under-voltage event rate {df.event.mean():.2f}"
                 + (f", over-voltage {df.over.mean():.2f}" if "over" in df else "") + ")\n")
    lines.append(agg.rename(index=LABEL).round(3).to_markdown())
    rng = np.random.default_rng(0)
    for base in BASES:
        ci = {}
        for arm in ARMS:
            if arm == base:
                continue
            diff = (daily.loc[arm] - daily.loc[base]) / daily.loc[base].mean()
            for c in CIM:
                x = diff[c].to_numpy()
                bs = rng.choice(x, (5000, len(x))).mean(1)
                ci[(arm, c)] = f"{100*x.mean():+.1f}% [{100*np.quantile(bs,.025):+.1f},{100*np.quantile(bs,.975):+.1f}]"
        lines.append(f"\nRelative to {LABEL[base]} (mean daily difference, 95% bootstrap CI over test days; negative = better):\n")
        tab = pd.DataFrame({c: {LABEL[a]: ci[(a, c)] for a in ARMS if a != base} for c in CIM})
        lines.append(tab.to_markdown())

txt = "\n".join(lines)
(R / "summary.md").write_text(txt)
print(txt)

# PIT histograms of bus voltages per arm, per grid
fig, axes = plt.subplots(len(dfs), len(ARMS), figsize=(2.6 * len(ARMS), 2.4 * len(dfs)), sharex=True)
axes = np.atleast_2d(axes)
for r, (g, df) in enumerate(dfs.items()):
    P = pits[g]
    for c, arm in enumerate(ARMS):
        sel = (df.arm == arm).to_numpy()
        v = P[sel].ravel()
        axes[r, c].hist(v, bins=20, range=(0, 1), density=True, color="#4C72B0")
        axes[r, c].axhline(1, color="k", lw=0.8, ls="--")
        if r == 0:
            axes[r, c].set_title(LABEL[arm])
        if c == 0:
            axes[r, c].set_ylabel(g.split("__")[1] + "\n" + g.split("__")[2][:10], fontsize=8)
fig.suptitle("PIT of bus |V| (flat = calibrated)")
fig.tight_layout()
fig.savefig(R / "pit_voltage.png", dpi=120)
