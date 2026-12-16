"""Second round: input-dependent, out-of-sample-calibrated marginals.

Reference arms (unchanged from run_arms.py, in-sample block residuals):
  arm0   Gaussian, independent
  arm1   Gaussian + Ledoit-Wolf correlation                      [FASE-like]
  arm2   block-empirical residuals + Gaussian copula
New arms (all uncertainty parameters from *honest* residuals: inside each outer fold, 7 inner folds
hold out 2 training days each, so every training residual/PIT is out-of-sample):
  arm1s  Gaussian, mean = point forecast, sd = sigma(x) (linear model of |residual| on inputs),
         scale factor per load chosen by minimum CRPS on honest residuals; LW correlation.
  arm2q  linear quantile regression of y on inputs at 23 levels (non-crossing by sorting,
         Gaussian-shaped tails by linear extrapolation in normal-score space, samples clipped to the
         training range of each load), recalibrated per
         load x quantity with the honest PIT distribution; Gaussian copula from honest PIT ranks.
1s and 2q share inputs and calibration data, so they differ only in the shape of the marginal.
Inputs x for a load at step t: [1, y(t-1d), y(t-7d), training-mean profile(t), 4-h block dummies].
All arms use common random numbers at each time step.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.covariance import LedoitWolf

import run_arms as ra
from run_arms import (SPD, N_BLOCK, load_grid, point_forecast, fit_uncertainty, emp_quantile, block_of,
                      crps_samples, energy_score, variogram_score)

ARMS = ["arm0", "arm1", "arm2", "arm1s", "arm2q"]
TAUS = np.r_[0.01, 0.025, np.arange(0.05, 0.951, 0.05), 0.975, 0.99]
ZK = norm.ppf(TAUS)
TAU_FINE = np.linspace(0.0005, 0.9995, 1000)


def feats(Yd, days, prof):
    days = np.asarray(days)
    nd, D = len(days), Yd.shape[2]
    blk = np.eye(N_BLOCK)[block_of(np.arange(SPD))][:, 1:]  # (96, 5)
    X = np.concatenate([np.ones((nd, SPD, D, 1)), Yd[days - 1][..., None], Yd[days - 7][..., None],
                        np.broadcast_to(prof, (nd, SPD, D))[..., None],
                        np.broadcast_to(blk[None, :, None, :], (nd, SPD, D, N_BLOCK - 1))], -1)
    E = ra.exo_feats(days, D)
    return X if E is None else np.concatenate([X, E], -1)


def solve(A, b):
    """np.linalg.solve over a batch of systems; a system that is exactly singular gets the minimum-norm least-squares
    solution instead, the others are solved as by np.linalg.solve (same result when none is singular)."""
    try:
        return np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        Af, bf = A.reshape(-1, *A.shape[-2:]), b.reshape(-1, *b.shape[-2:])
        out = np.empty(bf.shape)
        for i in range(len(Af)):
            try:
                out[i] = np.linalg.solve(Af[i], bf[i])
            except np.linalg.LinAlgError:
                out[i] = np.linalg.lstsq(Af[i], bf[i], rcond=None)[0]
        return out.reshape(b.shape)


def qr_irls(X, Y, taus, it=60):
    """Batched IRLS for linear quantile regression. X: (D,N,F), Y: (D,N) -> (D,K,F)."""
    D, N, F = X.shape
    I = 1e-9 * np.eye(F)
    B = solve(np.einsum("dnf,dng->dfg", X, X) + I, np.einsum("dnf,dn->df", X, Y)[..., None])[..., 0]
    B = np.repeat(B[:, None], len(taus), 1)
    sc = np.maximum(np.abs(Y - np.einsum("dnf,df->dn", X, B[:, 0])).mean(1), 1e-6)[:, None, None]
    t = taus[None, :, None]
    Xt = np.ascontiguousarray(X.transpose(0, 2, 1))  # (D,F,N)
    for i in range(it):
        R = Y[:, None, :] - B @ Xt  # (D,K,N)
        W = np.where(R > 0, t, 1 - t) / np.maximum(np.abs(R), sc * max(1e-3, 0.5 ** (i / 4)))
        XtW = Xt[:, None] * W[:, :, None, :]  # (D,K,F,N); weighted normal equations via batched BLAS matmul
        A = XtW @ X[:, None] + I
        B = solve(A, (XtW @ Y[:, None, :, None]))[..., 0]
    return B


def to_dnf(X):  # (nd,96,D,F) -> (D, nd*96, F)
    return X.transpose(2, 0, 1, 3).reshape(X.shape[2], -1, X.shape[3])


def fit_qr(Yd, days):
    """Linear QR per column. A column whose 1% and 99% training quantiles coincide (e.g. a 0.1 V smart-meter reading
    that barely moves) has every modelled quantile at that value: it gets the constant (intercept only), since its
    lags and profile would repeat the intercept and leave the regression singular."""
    prof = Yd[days].mean(0)
    X = to_dnf(feats(Yd, days, prof))
    y = Yd[days].transpose(2, 0, 1).reshape(Yd.shape[2], -1)
    s = y.std(1) + 1e-9
    Xs = X.copy()
    Xs[..., 1:4] /= s[:, None, None]
    q = np.quantile(y, [TAUS[0], TAUS[-1]], axis=1)
    flat = q[0] == q[1]
    B = np.zeros((len(y), len(TAUS), X.shape[-1]))
    B[flat, :, 0] = (q[0, flat] / s[flat])[:, None]
    if (~flat).any():
        B[~flat] = qr_irls(Xs[~flat], y[~flat] / s[~flat, None], TAUS)
    return dict(prof=prof, s=s, B=B)


def predict_qr(m, Yd, days, lo):
    X = feats(Yd, days, m["prof"]).copy()
    X[..., 1:4] /= m["s"][:, None]
    Q = np.einsum("nsdf,dkf->nsdk", X, m["B"]) * m["s"][:, None]
    return np.maximum(np.sort(Q, -1), lo[:, None])  # non-crossing + physical lower bound


def qf_eval(Qk, tau):
    """Qk: (D,K) quantiles at TAUS; tau: (S,D) -> (S,D). Piecewise linear in normal score, linear tails."""
    z = norm.ppf(np.clip(tau, 1e-6, 1 - 1e-6))
    lo = np.clip(np.searchsorted(ZK, z) - 1, 0, len(ZK) - 2)
    w = (z - ZK[lo]) / (ZK[lo + 1] - ZK[lo])
    c = np.arange(Qk.shape[0])
    return Qk[c, lo] * (1 - w) + Qk[c, lo + 1] * w


def pit_randomised(Qk, y, rng):
    """Qk: (N,D,K), y: (N,D) -> randomised PIT (N,D)."""
    out = np.empty_like(y)
    for i in range(len(y)):
        Qf = qf_eval(Qk[i], np.broadcast_to(TAU_FINE[:, None], (len(TAU_FINE), y.shape[1])))  # (1000, D)
        lo, hi = (Qf < y[i]).mean(0), (Qf <= y[i]).mean(0)
        out[i] = lo + rng.random(y.shape[1]) * (hi - lo)
    return np.clip(out, 0.0005, 0.9995)


def corr_lw(Z):
    C = LedoitWolf().fit(Z).covariance_
    d = np.sqrt(np.diag(C))
    return C / np.outer(d, d)


def fit_honest(Y, Yd, train_days, lo, rng):
    """Out-of-sample residuals / PITs on the training days (7 inner folds, each trained on 12 of 14 days)."""
    D = Y.shape[1]
    n = len(train_days) // 2
    holds = [[train_days[i], train_days[i + n]] for i in range(n)]  # 7 inner folds, 2 days held out each
    r, u, X = [], [], []
    for pred_d in holds:
        fit_d = [d for d in train_days if d not in pred_d]
        m = fit_qr(Yd, fit_d)
        Q = predict_qr(m, Yd, pred_d, lo).reshape(-1, D, len(TAUS))
        y = Yd[pred_d].reshape(-1, D)
        r.append(y - point_forecast(Y, fit_d, pred_d)[1].reshape(-1, D))
        u.append(pit_randomised(Q, y, rng))
        X.append(feats(Yd, pred_d, m["prof"]).reshape(-1, D, 4 + N_BLOCK - 1))
    r, u, X = np.concatenate(r), np.concatenate(u), np.concatenate(X)
    # sigma(x): least squares of |r| on inputs, per column; E|r| = sigma*sqrt(2/pi) for a Gaussian
    G = solve(np.einsum("ndf,ndg->dfg", X, X) + 1e-12 * np.eye(X.shape[2]),
              np.einsum("ndf,nd->df", X, np.abs(r))[..., None])[..., 0]
    floor = 0.05 * np.abs(r).mean(0) + 1e-9
    sig_h = np.maximum(np.einsum("ndf,df->nd", X, G), floor) * np.sqrt(np.pi / 2)
    # scale factor per column by minimum-CRPS estimation (EMOS-style) on the honest residuals
    cs = np.exp(np.linspace(np.log(0.2), np.log(5), 81))
    zz = (r / sig_h)[None] / cs[:, None, None]  # (C, N, D)
    crps = cs[:, None, None] * sig_h[None] * (zz * (2 * norm.cdf(zz) - 1) + 2 * norm.pdf(zz) - 1 / np.sqrt(np.pi))
    c = cs[crps.mean(1).argmin(0)]
    zs = (r / sig_h) / (r / sig_h).std(0)  # correlation input (scale-free)
    ranks = u.argsort(0).argsort(0) + 1
    zq = norm.ppf(ranks / (len(u) + 1))
    return dict(G=G, floor=floor, c=c, L1s=np.linalg.cholesky(corr_lw(zs) + 1e-10 * np.eye(D)),
                L2q=np.linalg.cholesky(corr_lw(zq) + 1e-10 * np.eye(D)), u_sorted=np.sort(u, 0),
                u_hon=u, z_hon=zs)


def run_grid(g, S, seed):
    f, Y, vm = load_grid(g)
    D = Y.shape[1]
    L = D // 2
    n_days = len(Y) // SPD
    Yd = Y.reshape(-1, SPD, D)
    rng = np.random.default_rng(seed)
    lo = np.concatenate([np.minimum(Y[:, :L].min(0), 0.0), np.full(L, -np.inf)])
    rows, pit_rows, diag = [], [], []
    weeks = [list(range(7 * w, 7 * w + 7)) for w in range(1, n_days // 7)]
    for wi, test_days in enumerate(weeks):
        train_days = [d for w in weeks if w is not test_days for d in w]
        yhat_tr, yhat_te = point_forecast(Y, train_days, test_days)
        old = fit_uncertainty(Yd[train_days] - yhat_tr)
        old["Lg"] = np.linalg.cholesky(old["R_gauss"] + 1e-10 * np.eye(D))
        old["Lc"] = np.linalg.cholesky(old["R_cop"] + 1e-10 * np.eye(D))
        hon = fit_honest(Y, Yd, train_days, lo, rng)
        mq = fit_qr(Yd, train_days)
        y_lo = np.maximum(Yd[train_days].min((0, 1)), lo)  # 2q samples stay inside the training range
        y_hi = Yd[train_days].max((0, 1))
        Q_te = predict_qr(mq, Yd, test_days, lo)  # (7,96,D,K)
        X_te = feats(Yd, test_days, mq["prof"])
        sig_te = np.maximum(np.einsum("nsdf,df->nsd", X_te, hon["G"]), hon["floor"]) * np.sqrt(np.pi / 2) * hon["c"]
        vmin_tr = vm.reshape(-1, SPD, vm.shape[1])[train_days][:, :, 1:].min(-1)
        tau_ev = float(np.quantile(vmin_tr, 0.10))
        diag.append(dict(fold=wi, mean_abs_corr_1s=np.abs(hon["L1s"] @ hon["L1s"].T - np.eye(D)).sum() / (D * D - D),
                         hon_res_std_scale_c=float(hon["c"].mean())))
        for di, d in enumerate(test_days):
            for s in range(SPD):
                t = d * SPD + s
                v_true, y_true = vm[t, 1:], Y[t]
                yh, k = yhat_te[di, s], block_of(s)
                z = rng.standard_normal((S, D))  # common random numbers across arms
                for arm in ARMS:
                    if arm == "arm0":
                        Ys = yh + old["sig"][k] * z
                    elif arm == "arm1":
                        Ys = yh + old["sig"][k] * (z @ old["Lg"].T)
                    elif arm == "arm2":
                        Ys = np.maximum(yh + emp_quantile(old["emp"][k], norm.cdf(z @ old["Lc"].T)), lo)
                    elif arm == "arm1s":
                        Ys = yh + sig_te[di, s] * (z @ hon["L1s"].T)
                    else:  # arm2q
                        u = norm.cdf(z @ hon["L2q"].T)
                        tau = emp_quantile(hon["u_sorted"], u)  # recalibration: honest PIT quantile
                        Ys = np.clip(qf_eval(Q_te[di, s], tau), y_lo, y_hi)
                    V = np.abs(f.solve(Ys[:, :L], Ys[:, L:], 1.0 + 0j))[:, 1:]
                    pit = (V < v_true).mean(0)
                    pit_p = (Ys[:, :L] < y_true[:L]).mean(0)
                    ptot = Ys[:, :L].sum(1)
                    rows.append(dict(
                        grid=g, fold=wi, day=d, step=s, arm=arm,
                        crps_v=crps_samples(V, v_true).mean(), es_v=energy_score(V, v_true),
                        vs_v=variogram_score(V, v_true), rmse_v=np.sqrt(((V.mean(0) - v_true) ** 2).mean()),
                        cov50=np.mean((pit > 0.25) & (pit < 0.75)), cov90=np.mean((pit > 0.05) & (pit < 0.95)),
                        p_event=(V.min(1) < tau_ev).mean(), event=float(v_true.min() < tau_ev),
                        crps_ptot=crps_samples(ptot[:, None], np.array([y_true[:L].sum()]))[0],
                        pit_ptot=(ptot < y_true[:L].sum()).mean(),
                        crps_p=crps_samples(Ys[:, :L], y_true[:L]).mean(),
                        cov90_p=np.mean((pit_p > 0.05) & (pit_p < 0.95)),
                    ))
                    pit_rows.append(pit)
        print(f"  {g} fold {wi} done", diag[-1], flush=True)
    return pd.DataFrame(rows), pit_rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("grids", nargs="+")
    ap.add_argument("--samples", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results2")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    for g in a.grids:
        df, pits = run_grid(g, a.samples, a.seed)
        df.to_parquet(out / f"{g}.parquet")
        np.save(out / f"{g}_pit.npy", np.array(pits, dtype=np.float32))
