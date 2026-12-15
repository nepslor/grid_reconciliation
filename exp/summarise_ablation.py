"""Summary of the ablation (run_ablation.py): gains against each level, with 95% bootstrap CIs over grids.

Gain of arm x over base b on one grid = mean daily voltage CRPS difference / base mean, in % (negative = x better),
as in summarise_grids.py. Within a configuration:
  B2 vs B2i   the copula's benefit (H1)          R3b vs R3a  full against diagonal weights (H1)
  R3a vs B2   the linearised projection (H2)     R3c vs R3a, R3o vs R3a  the learned map (all-bus / observed-only
  R3c vs R3o  what voltages at every bus add to the learned map         training targets), R3c vs B2, B2 vs B1
Across configurations, paired by day: the value of voltage data, arm@(metered, source) vs arm@(metered, none) (H2).
Diagnostic: mean pairwise correlation of the metered loads' honest P errors (rho_all, and rho_mid at midday).

Noise axis: the same comparisons against the smart-meter gain error, 0% (sm) to 2% at 50% metered.

usage: python summarise_ablation.py results9-abl      -> <results>/summary.md, gains.csv, fig_pv.png, fig_obs.png,
                                                          fig_volt.png, fig_noise.png
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest

from run_ablation import ACC, METER, PV, SM_ACC, VOLT, configs

COMP = [("B2", "B2i"), ("R3b", "R3a"), ("R3a", "B2"), ("R3c", "R3a"), ("R3o", "R3a"), ("R3c", "R3o"), ("R3c", "B2"),
        ("B2", "B1")]
VARMS = ["R3a", "R3b", "R3c", "R3o"]  # arms whose value of voltage data is reported
# Categorical slots in fixed order (dataviz reference palette, validated for light mode); "none" is the gray baseline.
SLOT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
VCOL = {"pmu": SLOT[0], "pmu_mag": SLOT[1], "sm": SLOT[2], "sm_noisy": SLOT[3], "none": "#8a8a8a"}
MARK = {"pmu": "o", "pmu_mag": "s", "sm": "^", "sm_noisy": "v", "none": "D"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
rng = np.random.default_rng(0)


def load(R):
    """-> daily CRPS (config, grid, arm, day) Series, and per (config, grid, arm) cov90, rho_all, rho_mid."""
    daily, side = [], []
    for k in configs():
        for p in sorted((R / k).glob("LV__*.parquet")):
            df = pd.read_parquet(p, columns=["arm", "day", "fold", "crps_v", "cov90", "rho_all", "rho_mid"])
            d = df.groupby(["arm", "day"]).crps_v.mean()
            daily.append(pd.concat({(k, p.stem): d}, names=["config", "grid"]))
            per_fold = df.groupby("fold")[["rho_all", "rho_mid"]].first().mean()
            side.append(df.groupby("arm").cov90.mean().rename("cov90").to_frame()
                        .assign(rho_all=per_fold.rho_all, rho_mid=per_fold.rho_mid, config=k, grid=p.stem))
    if not daily:
        raise SystemExit(f"no results under {R}")
    return pd.concat(daily), pd.concat(side).reset_index().set_index(["config", "grid", "arm"])


def gain(x, b):
    """x, b: daily CRPS Series indexed by day (same days) -> % gain."""
    return 100 * ((x - b) / b.mean()).mean()


def stats(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return dict(n=0, mean=np.nan, lo=np.nan, hi=np.nan, improved=0, p=np.nan)
    bs = rng.choice(x, (5000, len(x))).mean(1)
    k = int((x < 0).sum())
    return dict(n=len(x), mean=x.mean(), lo=np.quantile(bs, .025), hi=np.quantile(bs, .975), improved=k,
                p=binomtest(k, len(x)).pvalue)


def cell(s):
    return "–" if s["n"] == 0 else f"{s['mean']:+.1f} [{s['lo']:+.1f}, {s['hi']:+.1f}] {s['improved']}/{s['n']}"


def gains_table(daily):
    """Long table of per-grid gains: within-configuration comparisons and the value of voltage data."""
    C, rows = configs(), []
    have = set(daily.index.droplevel(["arm", "day"]).unique())
    for (k, g), d in daily.groupby(level=["config", "grid"]):
        d = d.droplevel(["config", "grid"])
        pv, m, v, _ = C[k]
        arms = d.index.get_level_values("arm").unique()
        for x, b in COMP:
            if x in arms and b in arms:
                rows.append(dict(config=k, grid=g, pv=pv, meter=m, volt=v, comp=f"{x} vs {b}", gain=gain(d[x], d[b])))
        ref = f"pv{pv:02d}-m{m}-none"
        if v != "none" and (ref, g) in have:
            d0 = daily.loc[(ref, g)]
            for a in VARMS:
                if a in arms and a in d0.index.get_level_values("arm"):
                    rows.append(dict(config=k, grid=g, pv=pv, meter=m, volt=v, comp=f"{a}: {v} vs none",
                                     gain=gain(d[a], d0[a].reindex(d[a].index))))
    return pd.DataFrame(rows)


def style(ax, title, ylabel="gain, % of base CRPS"):
    ax.set_title(title, color=INK, fontsize=10, loc="left")
    ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)


def errline(ax, xs, S, color, marker, label, dx=0.0):
    xs = np.asarray(xs, float) + dx
    mean, lo, hi = (np.array([s[c] for s in S]) for c in ("mean", "lo", "hi"))
    ax.errorbar(xs, mean, yerr=[mean - lo, hi - mean], color=color, marker=marker, ms=6, lw=1.5, capsize=3,
                elinewidth=1, label=label, markeredgecolor="white", markeredgewidth=0.8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    a = ap.parse_args()
    R = Path(a.results)
    daily, side = load(R)
    G = gains_table(daily)
    G.to_csv(R / "gains.csv", index=False)
    C = configs()
    have = daily.index.droplevel(["arm", "day"]).unique()
    n_by = pd.Series([k for k, _ in have]).value_counts()
    out = [f"# Ablation summary: {R.name}\n",
           "Gains in % of the base arm's voltage CRPS (negative = better): mean over grids, 95% bootstrap CI over "
           "grids, grids improved / grids.\n",
           "## Runs\n", pd.DataFrame({"grids": n_by.reindex(list(C)).fillna(0).astype(int),
                                      "PV %": [C[k][0] for k in C], "metered %": [C[k][1] for k in C],
                                      "voltage": [C[k][2] for k in C],
                                      "gain error %": [C[k][3] if C[k][3] is not None else "" for k in C]}
                                     ).to_markdown(), ""]
    S = lambda q: stats(G.query(q).gain) if len(G) else stats([])

    # ---- PV axis
    pv_cfg = {p: f"pv{p:02d}-m50-pmu" for p in PV}
    t = {}
    for p, k in pv_cfg.items():
        r = side.loc[k] if k in side.index.get_level_values("config") else None
        row = {"rho_all": np.nan, "rho_mid": np.nan} if r is None else \
            {"rho_all": r.groupby("grid").rho_all.first().mean(), "rho_mid": r.groupby("grid").rho_mid.first().mean()}
        row = {c: f"{v:.3f}" for c, v in row.items()}
        row.update({f"{x} vs {b}": cell(S(f"config == '{k}' and comp == '{x} vs {b}'")) for x, b in COMP})
        t[f"{p}%"] = row
    out += ["## PV axis (50% metered, PMU |V| and angle)\n",
            "rho: mean pairwise correlation of the metered loads' honest P errors (mean over grids), over all steps "
            "and at midday.\n", pd.DataFrame(t).T.to_markdown(), ""]

    # ---- observability axis
    out += ["## Observability axis (50% PV): rows metered share, columns voltage source\n",
            "With no voltage data, R3a and R3b equal B2 by construction: the projection can meet every row exactly "
            "(metered loads, and the unmetered loads at share x U), so the weights do not matter. R3o equals R3a "
            "there: it has no voltages to train on.\n"]
    for x, b in COMP:
        tt = pd.DataFrame({v: {f"{m}%": cell(S(f"config == 'pv50-m{m}-{v}' and comp == '{x} vs {b}'"))
                                for m in METER} for v in VOLT})
        out += [f"### {x} vs {b}\n", tt.to_markdown(), ""]
    out += ["## Value of voltage data: arm with the source against the same arm with none (50% PV)\n"]
    for arm in VARMS:
        tt = pd.DataFrame({v: {f"{m}%": cell(S(f"config == 'pv50-m{m}-{v}' and comp == '{arm}: {v} vs none'"))
                                for m in METER} for v in VOLT if v != "none"})
        out += [f"### {arm}\n", tt.to_markdown(), ""]

    # ---- noise axis
    noise = {0: "pv50-m50-sm"} | {a: f"pv50-m50-sm_noisy-acc{a:g}" for a in ACC} | {SM_ACC: "pv50-m50-sm_noisy"}
    noise = dict(sorted(noise.items()))
    ncomp = [f"{x} vs {b}" for x, b in [("R3a", "B2"), ("R3c", "R3a"), ("R3o", "R3a"), ("R3c", "R3o"), ("R3b", "R3a")]]
    t = {}
    for e, k in noise.items():
        v = "sm" if e == 0 else "sm_noisy"
        row = {c: cell(S(f"config == '{k}' and comp == '{c}'")) for c in ncomp}
        row.update({f"{a} vs none": cell(S(f"config == '{k}' and comp == '{a}: {v} vs none'")) for a in VARMS})
        t[f"{e:g}%"] = row
    out += ["## Noise axis (50% PV, 50% metered, smart-meter |V|): rows maximum gain error per meter\n",
            "0% is the noise-free sm cell; the others add a fixed gain error per meter ~ N(0, (e/3)^2) and 0.1 V "
            "resolution. 'vs none': the same arm without voltage data (value of the smart-meter voltages).\n",
            pd.DataFrame(t).T.to_markdown(), ""]

    # ---- absolute scores
    crps = (1e4 * daily.groupby(level=["config", "grid", "arm"]).mean().groupby(level=["config", "arm"]).mean()).unstack()
    out += ["## Mean voltage CRPS (1e-4 pu, mean over grids)\n", crps.reindex([k for k in C if k in crps.index])
            .round(2).to_markdown(), "",
            "## 90% interval coverage (mean over grids)\n",
            side.groupby(level=["config", "arm"]).cov90.mean().unstack().reindex([k for k in C if k in crps.index])
            .round(3).to_markdown(), ""]
    (R / "summary.md").write_text("\n".join(out))

    # ---- figures
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
    for j, col in enumerate(["rho_all", "rho_mid"]):
        Sr = []
        for p, k in pv_cfg.items():
            v = side.loc[k].groupby("grid")[col].first() if k in side.index.get_level_values("config") else []
            Sr.append(stats(v))
        errline(a1, PV, Sr, SLOT[j], "os"[j], {"rho_all": "all steps", "rho_mid": "midday"}[col])
    style(a1, "Correlation of metered loads' P errors", "mean pairwise correlation")
    for j, (x, b) in enumerate([("B2", "B2i"), ("R3b", "R3a"), ("R3a", "B2"), ("R3c", "R3a"), ("R3o", "R3a")]):
        errline(a2, PV, [S(f"config == '{pv_cfg[p]}' and comp == '{x} vs {b}'") for p in PV], SLOT[j], "o^svD"[j],
                f"{x} vs {b}", dx=(j - 2) * 1.2)
    style(a2, "Gains against PV penetration")
    for ax in (a1, a2):
        ax.set_xlabel("PV penetration, % of buildings", color=INK2, fontsize=9)
        ax.set_xticks(PV)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(R / "fig_pv.png", dpi=150)

    def by_meter(ax, comp_of, volts):
        for j, v in enumerate(volts):
            errline(ax, METER, [S(f"config == 'pv50-m{m}-{v}' and comp == '{comp_of(v)}'") for m in METER],
                    VCOL[v], MARK[v], v, dx=(j - (len(volts) - 1) / 2) * 1.2)
        ax.set_xlabel("metered share, % of loads", color=INK2, fontsize=9)
        ax.set_xticks(METER)

    fig, axs = plt.subplots(1, 4, figsize=(17, 3.8))
    for ax, (x, b) in zip(axs, [("R3a", "B2"), ("R3c", "R3a"), ("R3o", "R3a"), ("R3b", "R3a")]):
        by_meter(ax, lambda v: f"{x} vs {b}", VOLT)
        style(ax, f"{x} vs {b}")
    axs[0].legend(frameon=False, fontsize=8, title="voltage data", title_fontsize=8)
    fig.tight_layout()
    fig.savefig(R / "fig_obs.png", dpi=150)

    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, arm in zip(axs, ["R3a", "R3c", "R3o"]):
        by_meter(ax, lambda v: f"{arm}: {v} vs none", [v for v in VOLT if v != "none"])
        style(ax, f"{arm}: value of voltage data (vs none)")
    axs[0].legend(frameon=False, fontsize=8, title="voltage data", title_fontsize=8)
    fig.tight_layout()
    fig.savefig(R / "fig_volt.png", dpi=150)

    xs = np.arange(len(noise))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
    for j, arm in enumerate(["R3a", "R3c", "R3o"]):
        errline(a1, xs, [S(f"config == '{k}' and comp == '{arm}: {'sm' if e == 0 else 'sm_noisy'} vs none'")
                         for e, k in noise.items()], SLOT[j], "o^s"[j], arm, dx=(j - 1) * 0.08)
    style(a1, "Value of smart-meter voltages (vs none)")
    for j, c in enumerate(["R3o vs R3a", "R3c vs R3o"]):
        errline(a2, xs, [S(f"config == '{k}' and comp == '{c}'") for k in noise.values()], SLOT[3 + j], "vD"[j], c,
                dx=(j - 0.5) * 0.08)
    style(a2, "Learned map with noisy readings")
    for ax in (a1, a2):
        ax.set_xticks(xs, [f"{e:g}" for e in noise])
        ax.set_xlabel("smart-meter gain error, % (maximum, 3 sigma)", color=INK2, fontsize=9)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(R / "fig_noise.png", dpi=150)
    print((R / "summary.md").read_text())


if __name__ == "__main__":
    main()
