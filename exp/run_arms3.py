"""Third round: bias-free non-Gaussian marginals, an oracle, tail scores; March or summer-PV data.

Arms (all with common random numbers per time step; uncertainty from honest out-of-sample residuals,
7 inner folds holding out every 7th training day, unless marked in-sample):
  arm0    Gaussian, independent, in-sample block sd                         (reference)
  arm1    Gaussian + Ledoit-Wolf correlation, in-sample block sd            (FASE-like reference)
  arm1s   Gaussian, sd = c * sigma(x), c by minimum CRPS; LW correlation
  arm2s   scale-dependent conformal: yhat + sigma(x) * e, e drawn from the empirical distribution of
          honest standardised residuals (centred, so the mean is yhat); Gaussian copula from their ranks
  arm2qc  linear quantile regression + PIT recalibration (as arm2q in run_arms2), then shifted so its
          mean equals yhat; no clipping
  oracle  yhat + residual vectors resampled jointly from the *test* period in the same 4-h block
          (uses the answer: an upper bound on what better marginals/dependence can give this forecaster)
1s, 2s and 2qc share yhat, sigma(x) (1s, 2s) and calibration data. No arm is clipped.
Scores on |V| at non-root buses: CRPS, energy, variogram, RMSE of mean, 50/90% coverage, quantile loss
at 1/5/95/99%, Brier for feeder-min below the 5% and feeder-max above the 95% training quantiles.
Samples whose injection has no power-flow solution are dropped from the voltage scores; their share is
reported per arm as `infeasible`.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from pf import RadialFeeder
from run_arms import (SPD, N_BLOCK, load_grid, point_forecast, fit_uncertainty, emp_quantile, block_of,
                      crps_samples, energy_score, variogram_score)
from run_arms2 import TAUS, feats, fit_qr, predict_qr, qf_eval, pit_randomised, corr_lw

EXT = Path(__file__).resolve().parent.parent
ARMS = ["arm0", "arm1", "arm1s", "arm2s", "arm2qc", "oracle"]
QL = [0.01, 0.05, 0.95, 0.99]


def load_summer(g, data_dir="data-summer"):
    import run_arms as ra
    d = np.load(EXT / data_dir / f"{g}.npz")
    f = RadialFeeder(EXT / "data" / "grid_topology" / Path(*g.split("__")))
    assert list(d["bus_ids"]) == list(f.bus_ids)
    ra.EXO = d["exo"].reshape(-1, SPD, d["exo"].shape[-1]) if "exo" in d else None
    return f, np.hstack([d["P"], d["Q"]]), d["vm"]


def chol(C):
    return np.linalg.cholesky(C + 1e-10 * np.eye(len(C)))


def rank_normal(A):
    return norm.ppf((A.argsort(0).argsort(0) + 1) / (len(A) + 1))


def fit_honest(Y, Yd, train_days, lo, rng, keep=False):
    D = Y.shape[1]
    r, u, X, Qh, yh, dd = [], [], [], [], [], []
    for i in range(7):
        pred_d = train_days[i::7]
        fit_d = [d for d in train_days if d not in pred_d]
        m = fit_qr(Yd, fit_d)
        y = Yd[pred_d].reshape(-1, D)
        Qp = predict_qr(m, Yd, pred_d, lo).reshape(-1, D, len(TAUS))
        yp = point_forecast(Y, fit_d, pred_d)[1].reshape(-1, D)
        u.append(pit_randomised(Qp, y, rng))
        r.append(y - yp)
        if keep:
            Qh.append(Qp); yh.append(yp); dd.append(np.repeat(pred_d, Yd.shape[1]))
        Xf = feats(Yd, pred_d, m["prof"])
        X.append(Xf.reshape(-1, D, Xf.shape[-1]))
    r, u, X = np.concatenate(r), np.concatenate(u), np.concatenate(X)
    G = np.linalg.solve(np.einsum("ndf,ndg->dfg", X, X) + 1e-12 * np.eye(X.shape[2]),
                        np.einsum("ndf,nd->df", X, np.abs(r))[..., None])[..., 0]
    floor = 0.05 * np.abs(r).mean(0) + 1e-9
    sig_h = np.maximum(np.einsum("ndf,df->nd", X, G), floor) * np.sqrt(np.pi / 2)
    e = r / sig_h
    cs = np.exp(np.linspace(np.log(0.2), np.log(5), 81))
    zz = e[None] / cs[:, None, None]
    crps = cs[:, None, None] * sig_h[None] * (zz * (2 * norm.cdf(zz) - 1) + 2 * norm.pdf(zz) - 1 / np.sqrt(np.pi))
    c = cs[crps.mean(1).argmin(0)]
    e_c = e - e.mean(0)  # centred: arm2s mean = yhat exactly
    e_sd = e.std(0)
    e_sd[e_sd == 0] = 1.0  # Leave constant residuals unscaled.
    extra = dict(Qh=np.concatenate(Qh), yh=np.concatenate(yh), day=np.concatenate(dd)) if keep else {}
    return dict(**extra, G=G, floor=floor, c=c, r=r, e_sorted=np.sort(e_c, 0), u_sorted=np.sort(u, 0),
                L1s=chol(corr_lw(e / e_sd)), L2s=chol(corr_lw(rank_normal(e))), L2q=chol(corr_lw(rank_normal(u))))


def qloss(V, y, taus):
    q = np.quantile(V, taus, axis=0)  # (K, n)
    d = y[None] - q
    return np.maximum(np.array(taus)[:, None] * d, (np.array(taus)[:, None] - 1) * d).mean(1)


def run_grid(g, S, seed, scenario, fold_weeks, data_dir="data-summer"):
    f, Y, vm = load_summer(g, data_dir) if scenario == "summer" else load_grid(g)
    D = Y.shape[1]
    L = D // 2
    n_days = len(Y) // SPD
    Yd = Y.reshape(-1, SPD, D)
    vmd = vm.reshape(-1, SPD, vm.shape[1])
    rng = np.random.default_rng(seed)
    lo = np.full(D, -np.inf)  # QR quantiles unbounded (no clipping anywhere)
    n_w = n_days // 7 - 1
    folds = [list(range(7 + 7 * w, 7 + 7 * (w + fold_weeks))) for w in range(0, n_w, fold_weeks)]
    U_fine = np.broadcast_to(np.linspace(0.0005, 0.9995, 1000)[:, None], (1000, D))
    rows, pit_rows = [], []
    for fi, test_days in enumerate(folds):
        train_days = [d for d in range(7, 7 + 7 * n_w) if d not in test_days]
        yhat_tr, yhat_te = point_forecast(Y, train_days, test_days)
        old = fit_uncertainty(Yd[train_days] - yhat_tr)
        Lg = chol(old["R_gauss"])
        hon = fit_honest(Y, Yd, train_days, lo, rng)
        mq = fit_qr(Yd, train_days)
        Q_te = predict_qr(mq, Yd, test_days, lo)
        X_te = feats(Yd, test_days, mq["prof"])
        sig_te = np.maximum(np.einsum("nsdf,df->nsd", X_te, hon["G"]), hon["floor"]) * np.sqrt(np.pi / 2)
        tau_fine = emp_quantile(hon["u_sorted"], U_fine)
        r_te = Yd[test_days] - yhat_te  # oracle pool
        vtr = vmd[train_days][:, :, 1:]
        thr_lo, thr_hi = np.quantile(vtr.min(-1), 0.05), np.quantile(vtr.max(-1), 0.95)
        for di, d in enumerate(test_days):
            for s in range(SPD):
                v_true, y_true = vmd[d, s, 1:], Yd[d, s]
                yh, k = yhat_te[di, s], block_of(s)
                z = rng.standard_normal((S, D))
                for arm in ARMS:
                    if arm == "arm0":
                        Ys = yh + old["sig"][k] * z
                    elif arm == "arm1":
                        Ys = yh + old["sig"][k] * (z @ Lg.T)
                    elif arm == "arm1s":
                        Ys = yh + hon["c"] * sig_te[di, s] * (z @ hon["L1s"].T)
                    elif arm == "arm2s":
                        Ys = yh + sig_te[di, s] * emp_quantile(hon["e_sorted"], norm.cdf(z @ hon["L2s"].T))
                    elif arm == "arm2qc":
                        Qk = Q_te[di, s]
                        Ys = qf_eval(Qk, emp_quantile(hon["u_sorted"], norm.cdf(z @ hon["L2q"].T)))
                        Ys = Ys - qf_eval(Qk, tau_fine).mean(0) + yh
                    else:  # oracle
                        steps = np.where(block_of(np.arange(SPD)) == k)[0]
                        pool = r_te[:, steps].reshape(-1, D)
                        Ys = yh + pool[rng.integers(0, len(pool), S)]
                    V = np.abs(f.solve(Ys[:, :L], Ys[:, L:], 1.0 + 0j, strict=False))[:, 1:]
                    feas = ~np.isnan(V).any(1)  # samples with no power-flow solution are dropped and counted
                    V = V[feas]
                    pit = (V < v_true).mean(0)
                    ql = qloss(V, v_true, QL)
                    vmin, vmax = V.min(1), V.max(1)
                    rows.append(dict(
                        grid=g, fold=fi, day=d, step=s, arm=arm, infeasible=1 - feas.mean(),
                        crps_v=crps_samples(V, v_true).mean(), es_v=energy_score(V, v_true),
                        vs_v=variogram_score(V, v_true), rmse_v=np.sqrt(((V.mean(0) - v_true) ** 2).mean()),
                        cov50=np.mean((pit > 0.25) & (pit < 0.75)), cov90=np.mean((pit > 0.05) & (pit < 0.95)),
                        ql01=ql[0], ql05=ql[1], ql95=ql[2], ql99=ql[3],
                        p_event=(vmin < thr_lo).mean(), event=float(v_true.min() < thr_lo),
                        p_over=(vmax > thr_hi).mean(), over=float(v_true.max() > thr_hi),
                        crps_ptot=crps_samples(Ys[:, :L].sum(1)[:, None], np.array([y_true[:L].sum()]))[0],
                        pit_ptot=(Ys[:, :L].sum(1) < y_true[:L].sum()).mean(),
                        crps_p=crps_samples(Ys[:, :L], y_true[:L]).mean(),
                        cov90_p=np.mean(((Ys[:, :L] < y_true[:L]).mean(0) > 0.05) & ((Ys[:, :L] < y_true[:L]).mean(0) < 0.95)),
                    ))
                    pit_rows.append(pit)
        print(f"  {g} fold {fi} done", flush=True)
    return pd.DataFrame(rows), pit_rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("grids", nargs="+")
    ap.add_argument("--scenario", default="summer", choices=["summer", "march"])
    ap.add_argument("--fold-weeks", type=int, default=2)
    ap.add_argument("--samples", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results3")
    ap.add_argument("--data", default="data-summer", help="scenario folder under ext/ (summer only)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    for g in a.grids:
        df, pits = run_grid(g, a.samples, a.seed, a.scenario, a.fold_weeks, a.data)
        df.to_parquet(out / f"{g}.parquet")
        np.save(out / f"{g}_pit.npy", np.array(pits, dtype=np.float32))
