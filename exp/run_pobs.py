"""Partial observability: bottom-up vs weighted-projection reconciliation (arm 3) on the summer-PV scenario.

What the operator observes (history up to the forecast, all at 15 min):
  - smart meters (P, Q) on a random fraction of loads (--meter-frac, default 0.5);
  - P, Q at the transformer (root), which includes the unmetered loads and the losses;
  - |V| and angle at the repo's PMU buses (--pmu-level, default 20%; root excluded).
  Unmetered loads are never observed individually; the operator knows their annual energy (billing).
Forecast columns O = [P_met, Q_met, U_P, U_Q, |V|_pmu, angle_pmu], with U = transformer flow - metered sum.
Every column gets the same day-ahead machinery as before: point forecast on lags + profile + weather;
quantile regression + honest PIT recalibration; re-centred on the point forecast (as arm2qc); Gaussian copula
over all columns from honest PIT ranks. Expansion to all loads: unmetered load i gets share_i * U, with
share_i proportional to its annual energy.
Arms (common random numbers; every sample ends with an exact AC power flow):
  B1   bottom-up, Gaussian marginals (honest 4-h block sd) + LW correlation, inputs only   [FASE-like]
  B2   bottom-up, QR marginals + Gaussian copula, inputs only (2'c on the observable inputs)
  R3a  B2's joint sample of ALL columns (inputs + |V|, angle at PMUs), projected onto the power-flow
       manifold by weighted least squares with a diagonal W (inverse honest error variances, per block):
          min_x  sum_rows w (row(x) - target(z))^2   over all load injections x,
       rows: metered loads = z, sum of unmetered = U, unmetered i = share_i * U (prior),
       |V| and angle at PMUs = linearised power flow (Z-bus sensitivities, offset at the forecast mean).
  R3b  as R3a with W = inverse of the full honest error covariance of the observable rows (GLS).
Scores: |V| at all non-root buses (CRPS, energy, variogram, quantile losses, coverage, Brier), plus CRPS
split into PMU buses and the rest.

Voltage source (setup's `voltage`, for the ablation; run_grid here supports only the default "pmu"):
  pmu       |V| and angle at the PMU buses (default, as above)
  pmu_mag   |V| only at the PMU buses
  sm        |V| from the smart meters, at the buses of the metered loads (root bus excluded: fixed 1 pu)
  sm_noisy  as sm, with a fixed gain error per meter ~ N(0, (sm_acc/3)^2) (sm_acc = maximum error, read as a
            3-sigma bound) and the reading rounded to sm_res (pu). Random error is left out: it averages out
            over a 15-minute mean of many readings, while a gain error does not. The errors are drawn per bus from
            a seed of the grid id and the realization sm_rep, so grids get independent draws; a meter keeps its
            standard draw across metered shares, PV levels and accuracy levels, which only scale it.
  none      no voltage data: transformer P, Q and the metered loads only
The metered loads are nested across --meter-frac: 0.5 keeps the main study's draw, other shares add or remove
loads from it.
"""
import argparse
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.covariance import LedoitWolf

import run_arms as ra
from pf import RadialFeeder
from run_arms import SPD, N_BLOCK, block_of, point_forecast, emp_quantile, crps_samples, energy_score, variogram_score
from run_arms2 import fit_qr, predict_qr, qf_eval
from run_arms3 import fit_honest, chol, qloss, QL, EXT, corr_lw
from nested import nested_choice

ARMS = ["B1", "B2", "R3a", "R3b"]
VOLTAGE = ["pmu", "pmu_mag", "sm", "sm_noisy", "none"]


def pmu_indices(topo, bus_ids, pmu_level):
    """Return non-root PMU positions in the modelled feeder's bus order."""
    sel = pd.read_csv(topo / "pmu_penetration_selection.csv")
    selected = sel.loc[(sel.penetration_level == pmu_level) & ~sel.is_feeder_root.astype(bool), "bus"]
    # The source selection can include the transformer's upstream bus, outside the LV model.
    return np.flatnonzero(np.isin(bus_ids, selected.to_numpy()))


def setup(g, data_dir, meter_frac, pmu_level, seed, voltage="pmu", sm_acc=0.005, sm_res=0.1 / 230, sm_rep=0):
    d = np.load(EXT / data_dir / f"{g}.npz")
    info = pd.read_csv(EXT / data_dir / f"{g}_loads.csv")
    topo = EXT / "data" / "grid_topology" / Path(*g.split("__"))
    f = RadialFeeder(topo)
    ra.EXO = d["exo"].reshape(-1, SPD, d["exo"].shape[-1])
    P, Q = d["P"], d["Q"]
    L = P.shape[1]
    rng = np.random.default_rng(seed)
    base = rng.choice(L, int(round(0.5 * L)), replace=False)  # the main study's draw
    met = nested_choice(L, base, int(round(meter_frac * L)), [seed, 1])
    unm = np.setdiff1d(np.arange(L), met)
    if len(met) == 0 or len(unm) == 0:
        raise ValueError(f"{g}: meter fraction {meter_frac} leaves {len(met)} metered and {len(unm)} unmetered loads")
    if voltage in ("pmu", "pmu_mag"):
        vbus = pmu_indices(topo, f.bus_ids, pmu_level)
    elif voltage in ("sm", "sm_noisy"):
        vbus = np.unique(np.asarray(f.load_bus)[met])
        vbus = vbus[vbus > 0]
    elif voltage == "none":
        vbus = np.array([], int)
    else:
        raise ValueError(f"unknown voltage source {voltage}")
    vang = voltage == "pmu"
    vm_obs = d["vm"][:, vbus]
    if voltage == "sm_noisy":
        # one standard draw per bus of the grid, seeded by the grid id (independent across grids) and the realization
        z = np.random.default_rng([zlib.crc32(g.encode()), seed, 2, sm_rep]).standard_normal(len(f.bus_ids))
        vm_obs = np.round(vm_obs * (1 + sm_acc / 3 * z[vbus]) / sm_res) * sm_res
    V = d["vm"] * np.exp(1j * np.radians(d["va"]))
    s_bus = (P + 1j * Q) @ f.L / f.sn_mva
    I = np.conj(-s_bus[:, 1:] / V[:, 1:]) - f.y_sh[1:] * V[:, 1:]
    S0 = (s_bus[:, 0] + V[:, 0] * np.conj(-I.sum(1))) * f.sn_mva  # transformer flow, MW / Mvar
    U_P, U_Q = S0.real - P[:, met].sum(1), S0.imag - Q[:, met].sum(1)
    O = np.column_stack([P[:, met], Q[:, met], U_P, U_Q, vm_obs] + ([np.radians(d["va"][:, vbus])] if vang else []))
    share = info.annual_mwh.to_numpy()[unm]
    share = share / share.sum()
    # vbus: buses with voltage data; vang: angles too. "pmu" is the same array, kept for the code written for PMUs.
    # v_var: variance of a reading's own error (pu^2), known to the operator from the accuracy class: the gain
    # error, sm_acc read as 3 sigma, and the rounding to sm_res. Zero for the exact sources.
    v_var = (sm_acc / 3) ** 2 + sm_res ** 2 / 12 if voltage == "sm_noisy" else 0.0
    return dict(f=f, d=d, O=O, met=met, unm=unm, vbus=vbus, vang=vang, pmu=vbus, share=share, L=L, v_var=v_var,
                loss_frac=float(((S0.real - P.sum(1)) / np.abs(S0.real).clip(1e-6)).mean()))


def expand(z_in, S):
    """(n, 2m+2) observable inputs -> (n, 2L) all load injections (unmetered: share * U)."""
    m, L, met, unm, sh = len(S["met"]), S["L"], S["met"], S["unm"], S["share"]
    x = np.zeros((len(z_in), 2 * L))
    x[:, met], x[:, L + met] = z_in[:, :m], z_in[:, m:2 * m]
    x[:, unm] = z_in[:, [2 * m]] * sh
    x[:, L + unm] = z_in[:, [2 * m + 1]] * sh
    return x


def lin_rows(S):
    """Linearised |V| (and angle, if observed) at the voltage buses as functions of all load P, Q (MW):
    rows (k or 2k, 2L)."""
    f, vbus = S["f"], S["vbus"]
    Zl = f.Zt[np.ix_(vbus, f.load_bus)] / f.sn_mva
    R, X = Zl.real, Zl.imag
    return np.vstack([np.hstack([-R, -X])] + ([np.hstack([-X, R])] if S["vang"] else []))


def build_H(S):
    """Rows: one per observable column (same order as O), then one prior row per unmetered P and Q."""
    m, L, met, unm = len(S["met"]), S["L"], S["met"], S["unm"]
    u = len(unm)
    nO = S["O"].shape[1]
    H = np.zeros((nO + 2 * u, 2 * L))
    H[np.arange(m), met] = 1
    H[m + np.arange(m), L + met] = 1
    H[2 * m, unm] = 1
    H[2 * m + 1, L + unm] = 1
    H[2 * m + 2:nO] = lin_rows(S)
    H[nO + np.arange(u), unm] = 1
    H[nO + u + np.arange(u), L + unm] = 1
    return H, nO


def gains(S, H, nO, r_blk, diag):
    """Weighted LS gain G (2L, rows) so that x = t @ G.T, for one 4-h block's honest residuals r_blk.
    A |V| reading's variance is its forecast's (the residual's) plus the meter's own error variance S["v_var"]:
    the projection should not trust a reading more than the meter allows."""
    m, u, sh = len(S["met"]), len(S["unm"]), S["share"]
    sd = r_blk.std(0)
    constant = (sd == 0).any()
    sd += 1e-12
    v_var = np.zeros(len(sd))
    v_var[2 * m + 2:2 * m + 2 + len(S["vbus"])] = S.get("v_var", 0.0)
    # prior rows for each unmetered load: sd_i = share_i * sd_U / sqrt(sum share^2)
    sp = sh * sd[2 * m] / np.sqrt((sh ** 2).sum())
    sq = sh * sd[2 * m + 1] / np.sqrt((sh ** 2).sum())
    W = np.zeros((len(H), len(H)))
    if diag:
        W[:nO, :nO] = np.diag(1 / (sd ** 2 + v_var))
    else:
        # Shrink the correlation of the non-constant columns only; a constant column (zero spread) would
        # otherwise reach the shrinkage target through round-off. It keeps its diagonal weight, as in R3a.
        ok = r_blk.std(0) > 0
        Cz = np.eye(len(sd))
        Cz[np.ix_(ok, ok)] = LedoitWolf().fit(r_blk[:, ok] / sd[ok]).covariance_
        W[:nO, :nO] = np.linalg.inv(Cz * np.outer(sd, sd) + np.diag(v_var))
    W[nO:, nO:] = np.diag(1 / np.r_[sp, sq] ** 2 + 0.0)
    A = H.T @ W @ H
    # A constant meter's inverse variance would dominate a trace-based ridge on every load.
    ridge = 1e-12 * A.diagonal() if constant else 1e-12 * np.trace(A) / len(A)
    return np.linalg.solve(A + ridge * np.eye(len(A)), H.T @ W)


def run_grid(g, Smp, seed, data_dir, meter_frac, pmu_level, fold_weeks, max_folds=None):
    S = setup(g, data_dir, meter_frac, pmu_level, seed)
    f, O, L, d = S["f"], S["O"], S["L"], S["d"]
    m, k = len(S["met"]), len(S["pmu"])
    n_in = 2 * m + 2
    D = O.shape[1]
    vmd = d["vm"].reshape(-1, SPD, d["vm"].shape[1])
    Od = O.reshape(-1, SPD, D)
    n_days = len(O) // SPD
    rng = np.random.default_rng(seed)
    lo = np.full(D, -np.inf)
    n_w = n_days // 7 - 1
    folds = [list(range(7 + 7 * w, 7 + 7 * (w + fold_weeks))) for w in range(0, n_w, fold_weeks)][:max_folds]
    U_fine = np.broadcast_to(np.linspace(0.0005, 0.9995, 1000)[:, None], (1000, D))
    H, nO = build_H(S)
    lin = lin_rows(S)
    pmu_b = S["pmu"] - 1  # PMU positions in the non-root voltage vector
    oth_b = np.setdiff1d(np.arange(vmd.shape[2] - 1), pmu_b)
    rows = []
    print(f"{g}: {m} metered of {L} loads, {k} PMUs, mean loss share in U {S['loss_frac']:.3f}", flush=True)
    for fi, test_days in enumerate(folds):
        train_days = [x for x in range(7, 7 + 7 * n_w) if x not in test_days]
        _, yhat_te = point_forecast(O, train_days, test_days)
        hon = fit_honest(O, Od, train_days, lo, rng)
        r, blk_r = hon["r"], block_of(np.arange(len(hon["r"])) % SPD)
        sd_blk = np.stack([r[blk_r == b].std(0) for b in range(N_BLOCK)])
        Lg = chol(corr_lw((r / sd_blk[blk_r])[:, :n_in]))
        G_a = [gains(S, H, nO, r[blk_r == b], True) for b in range(N_BLOCK)]
        G_b = [gains(S, H, nO, r[blk_r == b], False) for b in range(N_BLOCK)]
        mq = fit_qr(Od, train_days)
        Q_te = predict_qr(mq, Od, test_days, lo)
        tau_fine = emp_quantile(hon["u_sorted"], U_fine)
        vtr = vmd[train_days][:, :, 1:]
        thr_lo, thr_hi = np.quantile(vtr.min(-1), 0.05), np.quantile(vtr.max(-1), 0.95)
        for di, day in enumerate(test_days):
            for s in range(SPD):
                v_true = vmd[day, s, 1:]
                yh, b = yhat_te[di, s], block_of(s)
                z = rng.standard_normal((Smp, D))
                Qk = Q_te[di, s]
                Zq = qf_eval(Qk, emp_quantile(hon["u_sorted"], norm.cdf(z @ hon["L2q"].T)))
                Zq = Zq - qf_eval(Qk, tau_fine).mean(0) + yh  # re-centred QR samples of all columns
                # offset of the linearised PMU rows at the forecast mean
                x_bar = expand(yh[None, :n_in], S)
                Vb = f.solve(x_bar[:, :L], x_bar[:, L:], 1.0 + 0j, strict=False)[0]
                c = np.r_[np.abs(Vb[S["pmu"]]), np.angle(Vb[S["pmu"]])] - lin @ x_bar[0]
                for arm in ARMS:
                    if arm == "B1":
                        X = expand(yh[:n_in] + sd_blk[b, :n_in] * (z[:, :n_in] @ Lg.T), S)
                    elif arm == "B2":
                        X = expand(Zq[:, :n_in], S)
                    else:
                        t = np.hstack([Zq[:, :n_in], Zq[:, n_in:] - c,
                                       Zq[:, [2 * m]] * S["share"], Zq[:, [2 * m + 1]] * S["share"]])
                        X = t @ (G_a if arm == "R3a" else G_b)[b].T
                    V = np.abs(f.solve(X[:, :L], X[:, L:], 1.0 + 0j, strict=False))[:, 1:]
                    feas = ~np.isnan(V).any(1)
                    V = V[feas]
                    cr = crps_samples(V, v_true)
                    pit = (V < v_true).mean(0)
                    ql = qloss(V, v_true, QL)
                    rows.append(dict(
                        grid=g, fold=fi, day=day, step=s, arm=arm, infeasible=1 - feas.mean(),
                        crps_v=cr.mean(), crps_pmu=cr[pmu_b].mean(), crps_other=cr[oth_b].mean(),
                        es_v=energy_score(V, v_true), vs_v=variogram_score(V, v_true),
                        rmse_v=np.sqrt(((V.mean(0) - v_true) ** 2).mean()),
                        cov50=np.mean((pit > 0.25) & (pit < 0.75)), cov90=np.mean((pit > 0.05) & (pit < 0.95)),
                        ql01=ql[0], ql05=ql[1], ql95=ql[2], ql99=ql[3],
                        p_event=(V.min(1) < thr_lo).mean(), event=float(v_true.min() < thr_lo),
                        p_over=(V.max(1) > thr_hi).mean(), over=float(v_true.max() > thr_hi),
                    ))
        print(f"  {g} fold {fi} done", flush=True)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("grids", nargs="+")
    ap.add_argument("--data", default="data-summer2-scr42")
    ap.add_argument("--meter-frac", type=float, default=0.5)
    ap.add_argument("--pmu-level", default="20%")
    ap.add_argument("--fold-weeks", type=int, default=2)
    ap.add_argument("--samples", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results5-pobs")
    ap.add_argument("--max-folds", type=int, default=None, help="smoke test: stop after this many folds")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    for g in a.grids:
        df = run_grid(g, a.samples, a.seed, a.data, a.meter_frac, a.pmu_level, a.fold_weeks, a.max_folds)
        df.to_parquet(out / f"{g}.parquet")
