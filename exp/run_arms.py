"""Bottom-up probabilistic forecasts of feeder voltages: arms 0, 1, 2 (+ 0e).

Chart variables: P, Q of every load (root voltage is fixed at 1.0 pu in this dataset).
Point forecaster (identical for all arms): day-ahead, per load and quantity, OLS on
[1, y(t-1d), y(t-7d), training-mean profile at time of day].
Uncertainty models, all fitted on training-fold residuals, scale per load x quantity x 4-h block:
  arm0  Gaussian marginals, independent
  arm1  Gaussian marginals, Gaussian covariance (Ledoit-Wolf correlation)   [FASE-like]
  arm2  empirical (non-Gaussian) marginals, Gaussian copula (Ledoit-Wolf)
  arm0e empirical marginals, independent (completes the 2x2 design)
Each sample of (P, Q) is mapped through AC power flow -> |V| at every bus.
Cross-validation: weeks 2, 3, 4 each used once as test week (week 1 = lag history only).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.covariance import LedoitWolf

from pf import RadialFeeder

DATA = Path(__file__).resolve().parent.parent / "data"
SPD = 96
N_BLOCK = 6  # 4-hour blocks
ARMS = ["arm0", "arm1", "arm0e", "arm2"]


def load_grid(g):
    f = RadialFeeder(DATA / "grid_topology" / Path(*g.split("__")))
    lp = pd.read_csv(DATA / "load_power" / Path(*g.split("__")).with_suffix(".csv"))
    P = lp[[f"load_{i}_p_mw" for i in f.load_ids]].to_numpy()
    Q = lp[[f"load_{i}_q_mvar" for i in f.load_ids]].to_numpy()
    b = pd.read_parquet(DATA / "power_flow_results" / g / "bus.parquet")
    vm = b.pivot(index="timestamp_utc", columns="bus", values="vm_pu")[f.bus_ids].to_numpy()
    assert len(vm) == len(P)
    return f, np.hstack([P, Q]), vm  # Y: (T, 2L) in MW / Mvar


EXO = None  # optional (days, 96, K) exogenous inputs at the target time, shared by all loads (e.g. weather)


def exo_feats(days, D):
    if EXO is None:
        return None
    return np.broadcast_to(EXO[np.asarray(days)][:, :, None, :], (len(days), SPD, D, EXO.shape[-1]))


def point_forecast(Y, train_days, target_days):
    """Returns forecasts for train and target days (dict day -> (96, 2L))."""
    T, D = Y.shape
    Yd = Y.reshape(-1, SPD, D)  # (days, 96, D)
    prof = Yd[train_days].mean(0)  # (96, D)

    def feats(days):
        X = np.stack([np.ones((len(days), SPD, D)), Yd[np.array(days) - 1], Yd[np.array(days) - 7],
                      np.broadcast_to(prof, (len(days), SPD, D))], -1)  # (nd, 96, D, 4)
        E = exo_feats(days, D)
        return X if E is None else np.concatenate([X, E], -1)

    Xtr = feats(train_days)
    ytr = Yd[train_days]
    F = Xtr.shape[-1]
    coef = np.zeros((D, F))
    for j in range(D):
        X = Xtr[:, :, j, :].reshape(-1, F)
        coef[j] = np.linalg.lstsq(X.T @ X + 1e-12 * np.eye(F), X.T @ ytr[:, :, j].ravel(), rcond=None)[0]
    pred = lambda days: np.einsum("nsdk,dk->nsd", feats(days), coef)
    return pred(train_days), pred(target_days)


def block_of(step):
    return (np.arange(SPD) // (SPD // N_BLOCK))[step]


def fit_uncertainty(res):
    """res: (n_train_days, 96, D) residuals. Returns fitted pieces for all arms."""
    nd, _, D = res.shape
    blk = np.broadcast_to(block_of(np.arange(SPD))[None, :], (nd, SPD))
    sig = np.zeros((N_BLOCK, D))
    emp = []  # per block: sorted residuals (n_b, D)
    z_ns = np.zeros_like(res)  # normal scores
    for k in range(N_BLOCK):
        r = res[blk == k]  # (n_b, D)
        sig[k] = r.std(0) + 1e-9
        emp.append(np.sort(r, 0))
        ranks = r.argsort(0).argsort(0) + 1
        z_ns[blk == k] = norm.ppf(ranks / (len(r) + 1))
    std_res = res / sig[blk]
    cov2corr = lambda C: C / np.sqrt(np.outer(np.diag(C), np.diag(C)))
    R_gauss = cov2corr(LedoitWolf().fit(std_res.reshape(-1, D)).covariance_)
    R_cop = cov2corr(LedoitWolf().fit(z_ns.reshape(-1, D)).covariance_)
    return dict(sig=sig, emp=emp, R_gauss=R_gauss, R_cop=R_cop)


def emp_quantile(sorted_r, u):
    """sorted_r: (n, D); u: (S, D) in (0,1) -> per-column interpolated quantiles."""
    n = sorted_r.shape[0]
    pos = u * (n + 1) - 1  # ranks/(n+1) convention
    lo = np.clip(np.floor(pos).astype(int), 0, n - 1)
    hi = np.clip(lo + 1, 0, n - 1)
    w = np.clip(pos - lo, 0, 1)
    cols = np.arange(sorted_r.shape[1])
    return sorted_r[lo, cols] * (1 - w) + sorted_r[hi, cols] * w


def sample(arm, fit, yhat, step, S, rng, lo_bound):
    """yhat: (D,) point forecast at one time step -> (S, D) samples."""
    D = yhat.size
    k = block_of(step)
    if arm in ("arm0", "arm0e"):
        z = rng.standard_normal((S, D))
    elif arm == "arm1":
        z = rng.standard_normal((S, D)) @ fit["Lg"].T
    else:
        z = rng.standard_normal((S, D)) @ fit["Lc"].T
    if arm in ("arm0", "arm1"):
        return yhat + fit["sig"][k] * z
    r = emp_quantile(fit["emp"][k], norm.cdf(z))
    return np.maximum(yhat + r, lo_bound)  # empirical marginals respect the load's observed lower bound


def crps_samples(X, y):
    """X: (S, n), y: (n,) -> (n,) CRPS (sorted-sample formula)."""
    S = X.shape[0]
    Xs = np.sort(X, 0)
    i = np.arange(1, S + 1)[:, None]
    term1 = np.abs(Xs - y).mean(0)
    term2 = ((2 * i - S - 1) * Xs).sum(0) / (S * S)
    return term1 - term2


def energy_score(X, y, shifts=20):
    t1 = np.linalg.norm(X - y, axis=1).mean()
    t2 = np.mean([np.linalg.norm(X - np.roll(X, s, 0), axis=1).mean() for s in range(1, shifts + 1)])
    return t1 - 0.5 * t2


def variogram_score(X, y, p=0.5):
    dy = np.abs(y[:, None] - y[None, :]) ** p
    dx = (np.abs(X[:, :, None] - X[:, None, :]) ** p).mean(0)
    iu = np.triu_indices(len(y), 1)
    return ((dy - dx)[iu] ** 2).sum()


def run_grid(g, S, seed):
    f, Y, vm = load_grid(g)
    D = Y.shape[1]
    L = D // 2
    n_days = len(Y) // SPD
    rng = np.random.default_rng(seed)
    lo_bound = np.concatenate([Y[:, :L].min(0), np.full(L, -np.inf)])  # P lower bound from data; Q free
    lo_bound[:L] = np.minimum(lo_bound[:L], 0.0)
    rows, pit_rows = [], []
    weeks = [list(range(7 * w, 7 * w + 7)) for w in range(1, n_days // 7)]
    for wi, test_days in enumerate(weeks):
        train_days = [d for w in weeks if w is not test_days for d in w]
        yhat_tr, yhat_te = point_forecast(Y, train_days, test_days)
        Yd = Y.reshape(-1, SPD, D)
        fit = fit_uncertainty(Yd[train_days] - yhat_tr)
        fit["Lg"] = np.linalg.cholesky(fit["R_gauss"] + 1e-10 * np.eye(D))
        fit["Lc"] = np.linalg.cholesky(fit["R_cop"] + 1e-10 * np.eye(D))
        # event threshold: 10% quantile of feeder-minimum |V| on training days
        vmin_tr = vm.reshape(-1, SPD, vm.shape[1])[train_days][:, :, 1:].min(-1)
        tau = float(np.quantile(vmin_tr, 0.10))
        for di, d in enumerate(test_days):
            for s in range(SPD):
                t = d * SPD + s
                v_true = vm[t, 1:]
                y_true = Y[t]
                for arm in ARMS:
                    Ys = sample(arm, fit, yhat_te[di, s], s, S, rng, lo_bound)
                    V = np.abs(f.solve(Ys[:, :L], Ys[:, L:], 1.0 + 0j))[:, 1:]
                    crps_v = crps_samples(V, v_true)
                    ptot = Ys[:, :L].sum(1)
                    pit = (V < v_true).mean(0)
                    rows.append(dict(
                        grid=g, fold=wi, day=d, step=s, arm=arm,
                        crps_v=crps_v.mean(), es_v=energy_score(V, v_true), vs_v=variogram_score(V, v_true),
                        rmse_v=np.sqrt(((V.mean(0) - v_true) ** 2).mean()),
                        cov50=np.mean((pit > 0.25) & (pit < 0.75)), cov90=np.mean((pit > 0.05) & (pit < 0.95)),
                        p_event=(V.min(1) < tau).mean(), event=float(v_true.min() < tau),
                        crps_ptot=crps_samples(ptot[:, None], np.array([y_true[:L].sum()]))[0],
                        pit_ptot=(ptot < y_true[:L].sum()).mean(),
                        crps_p=crps_samples(Ys[:, :L], y_true[:L]).mean(),
                    ))
                    pit_rows.append(np.concatenate([[len(rows) - 1], pit]))
        print(f"  {g} fold {wi} done (tau={tau:.4f})", flush=True)
    return pd.DataFrame(rows), pit_rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("grids", nargs="+")
    ap.add_argument("--samples", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    for g in a.grids:
        df, pits = run_grid(g, a.samples, a.seed)
        df.to_parquet(out / f"{g}.parquet")
        np.save(out / f"{g}_pit.npy", np.array([p[1:] for p in pits], dtype=np.float32))
