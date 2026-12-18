"""Summary of the ablation (run_ablation.py): gains against each level, with 95% bootstrap CIs over grids.

Gain of arm x over base b on one grid = mean daily voltage CRPS difference / base mean, in % (negative = x better),
as in summarise_grids.py. Within a configuration:
  B2 vs B2i   the copula's benefit (H1)          R3b vs R3a  full against diagonal weights (H1)
  R3a vs B2   the linearised projection (H2)     R3c vs R3a, R3o vs R3a  the learned map (all-bus / observed-only
  R3c vs R3o  what voltages at every bus add to the learned map         training targets), R3c vs B2, B2 vs B1
Across configurations, paired by day: the value of voltage data, arm@(PV, metered, source) vs arm@(PV, metered, none)
(H2). Diagnostic: mean pairwise correlation of the metered loads' honest P errors (rho_all; rho_mid at midday).
Every comparison is reported over the whole matrix (PV x metered x voltage source); the noise axis gives the same
against the smart-meter gain error, 0% (sm) to 2%, at 50% PV and 50% metered. sm_noisy configurations are read
from their realization folders <config>-r<i>/ and averaged per grid and day; the gain of each realization is
listed for the noise axis.

usage: python summarise_ablation.py results9-abl   -> <results>/summary.md, gains.csv and
  fig_pv.png      H1 along PV (50% metered, PMU): error correlation and gains
  fig_matrix.png  gains against metered share, one line per voltage source; rows comparisons, columns PV levels
  fig_volt.png    value of voltage data (vs none) for R3a, R3c, R3o; columns PV levels
  fig_pv_volt.png value of PMU and smart-meter voltages against PV, one line per metered share
  fig_noise.png   value of smart-meter voltages against the gain error
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest

from run_ablation import ACC, METER, PV, SM_ACC, VOLT, cfg, configs, rep_dirs

COMP = [("B2", "B2i"), ("R3b", "R3a"), ("R3a", "B2"), ("R3c", "R3a"), ("R3o", "R3a"), ("R3c", "R3o"), ("R3c", "B2"),
        ("B2", "B1")]
VARMS = ["R3a", "R3b", "R3c", "R3o"]  # arms whose value of voltage data is reported
# Categorical slots in fixed order (dataviz reference palette, validated for light mode); "none" is the gray baseline.
SLOT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
VCOL = {"pmu": SLOT[0], "pmu_mag": SLOT[1], "sm": SLOT[2], "sm_noisy": SLOT[3], "none": "#8a8a8a"}
MARK = {"pmu": "o", "pmu_mag": "s", "sm": "^", "sm_noisy": "v", "none": "D"}
MCOL = {25: "#8bb8ec", 50: "#257de0", 75: "#1a4f8f"}  # metered share: one hue, light to dark (ordinal)
MMARK = {25: "o", 50: "s", 75: "^"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
rng = np.random.default_rng(0)


def load(R):
    """-> daily CRPS (config, grid, arm, day) Series, averaged over the realizations of sm_noisy configurations;
    per (config, grid, arm) cov90, rho_all, rho_mid and the number of realizations; daily CRPS of each realization
    (config, grid, rep, arm, day) for the sm_noisy configurations."""
    daily, side, per_rep = [], [], []
    for k, (_, _, v, _) in configs().items():
        files = {}
        for d in rep_dirs(R, k, v):
            i = int(d.name.rsplit("-r", 1)[1]) if v == "sm_noisy" else 0  # the realization, from the folder name
            for p in sorted(d.glob("LV__*.parquet")):
                files.setdefault(p.stem, []).append((i, p))
        for g, fs in files.items():
            dd, sd = [], []
            for i, p in fs:
                df = pd.read_parquet(p, columns=["arm", "day", "fold", "crps_v", "cov90", "rho_all", "rho_mid"])
                dd.append(df.groupby(["arm", "day"]).crps_v.mean())
                per_fold = df.groupby("fold")[["rho_all", "rho_mid"]].first().mean()
                sd.append(df.groupby("arm").cov90.mean().rename("cov90").to_frame()
                          .assign(rho_all=per_fold.rho_all, rho_mid=per_fold.rho_mid))
                if v == "sm_noisy":
                    per_rep.append(pd.concat({(k, g, i): dd[-1]}, names=["config", "grid", "rep"]))
            daily.append(pd.concat({(k, g): pd.concat(dd, axis=1).mean(1)}, names=["config", "grid"]))
            side.append(pd.concat(sd).groupby(level="arm").mean().assign(config=k, grid=g, reps=len(fs)))
    if not daily:
        raise SystemExit(f"no results under {R}")
    per_rep = pd.concat(per_rep) if per_rep else None
    return pd.concat(daily), pd.concat(side).reset_index().set_index(["config", "grid", "arm"]), per_rep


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
        ref = cfg(pv, m, "none")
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
    daily, side, per_rep = load(R)
    G = gains_table(daily)
    G.to_csv(R / "gains.csv", index=False)
    C = configs()
    GS = {key: stats(g.gain) for key, g in G.groupby(["config", "comp"])} if len(G) else {}
    S = lambda k, c: GS.get((k, c), stats([]))
    have = daily.index.droplevel(["arm", "day"]).unique()
    n_by = pd.Series([k for k, _ in have]).value_counts()
    rr = side[side.reps.notna()].groupby(level="config").reps.agg(["min", "max"]).astype(int)
    nrep = {k: (f"{r['min']}" if r["min"] == r["max"] else f"{r['min']}-{r['max']}") for k, r in rr.iterrows()
            if C[k][2] == "sm_noisy"}
    rows_pm = [(p, m) for p in PV for m in METER]
    lab = lambda p, m: f"PV {p}%, m {m}%"
    out = [f"# Ablation summary: {R.name}\n",
           "Gains in % of the base arm's voltage CRPS (negative = better): mean over grids, 95% bootstrap CI over "
           "grids, grids improved / grids. m = metered share.\n",
           "## Runs\n", pd.DataFrame({"grids": n_by.reindex(list(C)).fillna(0).astype(int),
                                      "PV %": [C[k][0] for k in C], "metered %": [C[k][1] for k in C],
                                      "voltage": [C[k][2] for k in C],
                                      "gain error %": [C[k][3] if C[k][3] is not None else "" for k in C],
                                      "realizations": [nrep.get(k, "") for k in C]}
                                     ).to_markdown(), ""]

    # ---- H1 along PV, and the error correlation over the matrix
    pv_cfg = {p: cfg(p, 50, "pmu") for p in PV}
    configs_with = set(side.index.get_level_values("config"))
    rho = lambda k, col: side.loc[k].groupby("grid")[col].first() if k in configs_with else pd.Series(dtype=float)
    t = {}
    for p, k in pv_cfg.items():
        row = {c: f"{rho(k, c).mean():.3f}" for c in ("rho_all", "rho_mid")}
        row.update({f"{x} vs {b}": cell(S(k, f"{x} vs {b}")) for x, b in COMP})
        t[f"{p}%"] = row
    rt = pd.DataFrame({f"m {m}%": {f"{p}%": f"{rho(cfg(p, m, 'pmu'), 'rho_mid').mean():.3f}" for p in PV}
                       for m in METER})
    out += ["## H1 along PV (50% metered, PMU |V| and angle)\n",
            "rho: mean pairwise correlation of the metered loads' honest P errors (mean over grids), over all steps "
            "and at midday.\n", pd.DataFrame(t).T.to_markdown(), "",
            "Midday error correlation by PV (rows) and metered share (columns):\n", rt.to_markdown(), ""]

    # ---- the matrix
    out += ["## The matrix: rows PV and metered share, columns voltage source\n",
            "With no voltage data, R3a and R3b equal B2 by construction: the projection can meet every row exactly "
            "(metered loads, and the unmetered loads at share x U), so the weights do not matter. R3o equals R3a "
            "there: it has no voltages to train on.\n"]
    for x, b in COMP:
        tt = pd.DataFrame({v: {lab(p, m): cell(S(cfg(p, m, v), f"{x} vs {b}")) for p, m in rows_pm} for v in VOLT})
        out += [f"### {x} vs {b}\n", tt.to_markdown(), ""]
    out += ["## Value of voltage data: the arm with the source against the same arm with none\n"]
    for arm in VARMS:
        tt = pd.DataFrame({v: {lab(p, m): cell(S(cfg(p, m, v), f"{arm}: {v} vs none")) for p, m in rows_pm}
                           for v in VOLT if v != "none"})
        out += [f"### {arm}\n", tt.to_markdown(), ""]

    # ---- noise axis
    noise = dict(sorted(({0: cfg(50, 50, "sm"), SM_ACC: cfg(50, 50, "sm_noisy")}
                         | {e: f"pv50-m50-sm_noisy-acc{e:g}" for e in ACC}).items()))
    vname = lambda e: "sm" if e == 0 else "sm_noisy"
    ncomp = [f"{x} vs {b}" for x, b in [("R3a", "B2"), ("R3c", "R3a"), ("R3o", "R3a"), ("R3c", "R3o"), ("R3b", "R3a")]]
    t = {}
    for e, k in noise.items():
        row = {c: cell(S(k, c)) for c in ncomp}
        row.update({f"{a} vs none": cell(S(k, f"{a}: {vname(e)} vs none")) for a in VARMS})
        t[f"{e:g}%"] = row
    out += ["## Noise axis (50% PV, 50% metered, smart-meter |V|): rows maximum gain error per meter\n",
            "0% is the noise-free sm cell; the others add a fixed gain error per meter ~ N(0, (e/3)^2) and 0.1 V "
            "resolution, averaged over the realizations of the errors. 'vs none': the same arm without voltage data "
            "(value of the smart-meter voltages).\n",
            pd.DataFrame(t).T.to_markdown(), ""]
    if per_rep is not None:
        ref_k = cfg(50, 50, "none")
        ref = daily.loc[ref_k] if ref_k in configs_with else None

        def rep_gain(k, i, x, b):
            """Mean over grids of the gain of x over b (or over x without voltage data) in realization i."""
            gs = []
            for g in per_rep.loc[k].index.get_level_values("grid").unique():
                d = per_rep.loc[(k, g)]
                if i not in d.index.get_level_values("rep"):
                    continue
                d = d.loc[i]
                if b != "none":
                    gs.append(gain(d[x], d[b]))
                elif ref is not None and g in ref.index.get_level_values("grid"):
                    gs.append(gain(d[x], ref.loc[g][x].reindex(d[x].index)))
            return np.mean(gs) if gs else np.nan

        t = {}
        for e, k in noise.items():
            if e == 0 or k not in per_rep.index.get_level_values("config"):
                continue
            n_i = int(per_rep.loc[k].index.get_level_values("rep").max()) + 1
            t[f"{e:g}%"] = {f"{x} vs {b}": " / ".join(f"{rep_gain(k, i, x, b):+.1f}" for i in range(n_i))
                            for x, b in [("R3a", "none"), ("R3b", "none"), ("R3c", "none"), ("R3o", "R3a")]}
        out += ["Mean gain over grids in each realization of the gain errors (realization 0 / 1 / ...): the spread "
                "shows how much one draw of the meter errors moves the result.\n", pd.DataFrame(t).T.to_markdown(), ""]

    # ---- absolute scores
    order = [k for k in C if k in configs_with]
    crps = (1e4 * daily.groupby(level=["config", "grid", "arm"]).mean().groupby(level=["config", "arm"]).mean()).unstack()
    out += ["## Mean voltage CRPS (1e-4 pu, mean over grids)\n", crps.reindex(order).round(2).to_markdown(), "",
            "## 90% interval coverage (mean over grids)\n",
            side.groupby(level=["config", "arm"]).cov90.mean().unstack().reindex(order).round(3).to_markdown(), ""]
    (R / "summary.md").write_text("\n".join(out))

    # ---- figures
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
    for j, col in enumerate(["rho_all", "rho_mid"]):
        errline(a1, PV, [stats(rho(pv_cfg[p], col)) for p in PV], SLOT[j], "os"[j],
                {"rho_all": "all steps", "rho_mid": "midday"}[col])
    style(a1, "Correlation of metered loads' P errors", "mean pairwise correlation")
    for j, (x, b) in enumerate([("B2", "B2i"), ("R3b", "R3a"), ("R3a", "B2"), ("R3c", "R3a"), ("R3o", "R3a")]):
        errline(a2, PV, [S(pv_cfg[p], f"{x} vs {b}") for p in PV], SLOT[j], "o^svD"[j], f"{x} vs {b}",
                dx=(j - 2) * 1.2)
    style(a2, "Gains against PV (50% metered, PMU)")
    for ax in (a1, a2):
        ax.set_xlabel("PV penetration, % of buildings", color=INK2, fontsize=9)
        ax.set_xticks(PV)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(R / "fig_pv.png", dpi=150)

    def grid_fig(rows, comp_of, volts, name, row_title):
        """Small multiples: one row per entry of rows, one column per PV level; x = metered share."""
        fig, axs = plt.subplots(len(rows), len(PV), figsize=(3.2 * len(PV), 2.7 * len(rows)), sharey="row",
                                squeeze=False)
        for i, r in enumerate(rows):
            for j, p in enumerate(PV):
                ax = axs[i, j]
                for jv, v in enumerate(volts):
                    errline(ax, METER, [S(cfg(p, m, v), comp_of(r, v)) for m in METER], VCOL[v], MARK[v], v,
                            dx=(jv - (len(volts) - 1) / 2) * 1.2)
                style(ax, f"{row_title(r)}, PV {p}%" if j == 0 else f"PV {p}%", "gain, %" if j == 0 else "")
                ax.set_xticks(METER)
                if i == len(rows) - 1:
                    ax.set_xlabel("metered share, %", color=INK2, fontsize=9)
        axs[0, -1].legend(frameon=False, fontsize=8, title="voltage data", title_fontsize=8)
        fig.tight_layout()
        fig.savefig(R / name, dpi=130)

    grid_fig([("R3a", "B2"), ("R3c", "R3a"), ("R3o", "R3a"), ("R3b", "R3a"), ("B2", "B2i")],
             lambda r, v: f"{r[0]} vs {r[1]}", VOLT, "fig_matrix.png", lambda r: f"{r[0]} vs {r[1]}")
    grid_fig(["R3a", "R3c", "R3o"], lambda arm, v: f"{arm}: {v} vs none", [v for v in VOLT if v != "none"],
             "fig_volt.png", lambda arm: f"{arm} vs none")

    fig, axs = plt.subplots(2, 3, figsize=(13, 7), sharey="row")
    for i, v in enumerate(["pmu", "sm"]):
        for j, arm in enumerate(["R3a", "R3c", "R3o"]):
            ax = axs[i, j]
            for jm, m in enumerate(METER):
                errline(ax, PV, [S(cfg(p, m, v), f"{arm}: {v} vs none") for p in PV], MCOL[m], MMARK[m],
                        f"{m}% metered", dx=(jm - 1) * 1.2)
            style(ax, f"{arm}: value of {v} voltages (vs none)", "gain, %" if j == 0 else "")
            ax.set_xticks(PV)
            if i == 1:
                ax.set_xlabel("PV penetration, % of buildings", color=INK2, fontsize=9)
    axs[0, -1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(R / "fig_pv_volt.png", dpi=150)

    xs = np.arange(len(noise))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
    for j, arm in enumerate(["R3a", "R3b", "R3c"]):  # R3o is in the right panel, on its own scale
        errline(a1, xs, [S(k, f"{arm}: {vname(e)} vs none") for e, k in noise.items()], SLOT[j], "o^s"[j], arm,
                dx=(j - 1) * 0.08)
    style(a1, "Value of smart-meter voltages (vs none)")
    for j, c in enumerate(["R3o vs R3a", "R3c vs R3o"]):
        errline(a2, xs, [S(k, c) for k in noise.values()], SLOT[3 + j], "vD"[j], c, dx=(j - 0.5) * 0.08)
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
