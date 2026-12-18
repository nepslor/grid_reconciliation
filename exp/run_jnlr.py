"""Partial observability with JNLR: exact nonlinear projection and a CRPS-trained projection map.

Same setting, forecasts and samples as run_pobs.py (50% meters, transformer P/Q, PMUs at 20% buses).
Arms (common random numbers; every arm ends with the exact numpy power flow for the voltages):
  B1   bottom-up, Gaussian marginals + LW correlation                      (as run_pobs)
  B2   bottom-up, QR marginals + Gaussian copula                           (as run_pobs)
  R3a  weighted LS projection, power flow linearised at the forecast mean  (as run_pobs)
       W: inverse honest error variances per 4-h block; a noisy |V| reading (sm_noisy) adds the meter's
       own error variance, known from its accuracy class, so its offset is not taken as exact
  R3e  the same weighted projection solved exactly on the nonlinear power-flow manifold with
       the algorithm of jnlr.reconcile.make_solver (kkt_solver.py: same Gauss-Newton/KKT iteration, reverse-mode
       Jacobian; standardised coordinates, so W = I and the damping is negligible)
  R3c  learned projection: a jnlr ManifoldMap variant (CRPSManifoldMap) whose latent coordinates are
       all load injections and whose decoder is the JAX power flow. Input: the joint sample, the point
       forecast and the time of day; output: a correction to R3a's injections (zero at initialisation,
       so it starts exactly at R3a). Trained per fold to minimise the CRPS of |V| at all buses on the
       honest (inner-fold) forecasts of the training days, early-stopped on held-out training days.
For the ablation (run_ablation.py), --arms also accepts
  B2i  bottom-up as B2 with independent columns (no copula), to measure the copula's benefit
  R3b  as R3a with W = inverse of the full (Ledoit-Wolf) honest error covariance, per block (run_pobs.gains)
  R3o  as R3c, trained only on the voltages the operator observes: the CRPS of |V| at the buses with voltage
       data, against the readings (noisy ones for sm_noisy), also for early stopping. R3c instead assumes
       historical |V| at every bus (e.g. a measurement campaign). With no voltage data R3o is R3a.
and --voltage chooses the voltage data (run_pobs.setup): pmu (default), pmu_mag, sm, sm_noisy or none.
Diagnostic per fold, in every row: mean pairwise correlation of the metered loads' honest P errors, over all
steps (rho_all) and at midday, 09:00-16:00 UTC (rho_mid). crps_pmu is the CRPS at the buses with voltage data.
Load scores, from the same (feasible) samples as the voltages, against the true injections, in MW / Mvar:
crps_p_met, crps_q_met (mean over the metered loads), crps_p_unm, crps_q_unm (mean over the unmetered loads) and
crps_p_unm_tot (their total P). Every arm's voltages are the power flow of its load samples, so these show what
reconciliation does to the loads themselves.
"""
import argparse
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pandas as pd
from jnlr.learn.manifold_map import ManifoldMap, _make_residual_network
from scipy.stats import norm

import run_arms as ra
from jax_pf import JaxFeeder
from kkt_solver import make_solver
from run_arms import SPD, N_BLOCK, block_of, point_forecast, emp_quantile, crps_samples, energy_score, variogram_score
from run_arms2 import fit_qr, predict_qr, qf_eval, ZK
from run_arms3 import fit_honest, chol, qloss, QL, corr_lw
from run_pobs import setup, expand, lin_rows, build_H, gains, VOLTAGE

ARMS = ["B1", "B2", "R3a", "R3e", "R3c"]  # main study
ALL_ARMS = ["B1", "B2", "B2i", "R3a", "R3b", "R3e", "R3c", "R3o"]
MIDDAY = slice(36, 64)  # 09:00-16:00 UTC, as in prelim_scenario.py


def mean_corr(R):
    """Mean pairwise correlation of the columns of R with non-zero spread (nan if fewer than two)."""
    R = R[:, R.std(0) > 0]
    if R.shape[1] < 2:
        return np.nan
    return float(np.corrcoef(R.T)[np.triu_indices(R.shape[1], 1)].mean())


def jcrps(V, y):
    """V: (B, S, n), y: (B, n) -> mean CRPS (sorted-sample formula, as crps_samples)."""
    S = V.shape[1]
    Vs = jnp.sort(V, axis=1)
    i = jnp.arange(1, S + 1)[None, :, None]
    return (jnp.abs(Vs - y[:, None]).mean(1) - ((2 * i - S - 1) * Vs).sum(1) / S ** 2).mean()


class CRPSManifoldMap(ManifoldMap):
    """ManifoldMap variant: decoder = power flow from latent injections; the network sees context features
    beyond the ambient point and corrects a given coordinate guess; trained on the CRPS of decoded
    quantities against realisations (the base class only offers squared-distance objectives)."""

    def __init__(self, decoder, feat_dim, intrinsic_dim, coord_scale, hidden_sizes=(128, 128), key=0):
        self.decoder = decoder
        self.input_dim, self.intrinsic_dim = feat_dim, intrinsic_dim
        self.coord_scale = jnp.asarray(coord_scale)
        self._network = _make_residual_network(tuple(hidden_sizes), intrinsic_dim)
        self.key, k0 = jax.random.split(jax.random.key(key))
        self.params = self._network.init(k0, jnp.zeros((feat_dim,)))["params"]
        self.loss_history = jnp.empty((0,))

    def coords(self, params, feat, guess):
        return guess + self.coord_scale * self._network.apply({"params": params}, feat)

    def predict_coords(self, feat, guess):
        if not hasattr(self, "_pc"):
            self._pc = jax.jit(jax.vmap(self.coords, in_axes=(None, 0, 0)))
        return np.asarray(self._pc(self.params, jnp.asarray(feat), jnp.asarray(guess)))

    def fit_crps(self, F, G, Y, tr, va, n_steps=1500, batch=16, n_samp=32, lr=1e-3, eval_every=100, log=None,
                 name="R3c"):
        """F: (N, S, feat), G: (N, S, latent) guesses, Y: (N, n) realisations; tr/va: instance indices."""
        F, G, Y = jnp.asarray(F), jnp.asarray(G), jnp.asarray(Y)
        dec = jax.vmap(jax.vmap(self.decoder))
        fwd = jax.vmap(jax.vmap(self.coords, in_axes=(None, 0, 0)), in_axes=(None, 0, 0))
        tr, va = jnp.asarray(tr), jnp.asarray(va)

        def loss(params, idx, sidx):
            f, g = F[idx][:, sidx], G[idx][:, sidx]
            return 1e4 * jcrps(dec(fwd(params, f, g)), Y[idx])

        opt = optax.adam(lr)

        @jax.jit
        def step(params, st, key):
            k1, k2 = jax.random.split(key)
            idx = tr[jax.random.randint(k1, (batch,), 0, len(tr))]
            sidx = jax.random.permutation(k2, F.shape[1])[:n_samp]
            l, gr = jax.value_and_grad(loss)(params, idx, sidx)
            up, st = opt.update(gr, st, params)
            return optax.apply_updates(params, up), st, l

        @jax.jit
        def val(params):
            def one(c, i):
                return c + loss(params, i[None], jnp.arange(F.shape[1])), None
            return jax.lax.scan(one, 0.0, va)[0] / len(va)

        params, st, key = self.params, opt.init(self.params), self.key
        best, best_p, hist = float(val(params)), params, []
        v0 = best
        for it in range(n_steps):
            key, k = jax.random.split(key)
            params, st, l = step(params, st, k)
            hist.append(float(l))
            if (it + 1) % eval_every == 0:
                v = float(val(params))
                if v < best:
                    best, best_p = v, params
        self.params, self.key, self.loss_history = best_p, key, jnp.asarray(hist)
        if log:
            log(f"    {name}: val CRPS (1e-4 pu) at R3a start {v0:.4f} -> best {best:.4f}")
        return best


def qf_eval_b(Qk, tau):
    """Batched qf_eval. Qk: (N, D, K), tau: (N, S, D) -> (N, S, D)."""
    z = norm.ppf(np.clip(tau, 1e-6, 1 - 1e-6))
    lo = np.clip(np.searchsorted(ZK, z) - 1, 0, len(ZK) - 2)
    w = (z - ZK[lo]) / (ZK[lo + 1] - ZK[lo])
    Qt = np.swapaxes(Qk, 1, 2)[:, None]  # (N, 1, K, D)
    q0 = np.take_along_axis(Qt, lo[:, :, None, :], 2)[:, :, 0]
    q1 = np.take_along_axis(Qt, lo[:, :, None, :] + 1, 2)[:, :, 0]
    return q0 * (1 - w) + q1 * w


def run_grid(g, Smp, seed, data_dir, meter_frac, pmu_level, fold_weeks, max_folds, n_it, n_steps, s_train, jac,
             arms=ARMS, voltage="pmu", sm_acc=0.005, sm_res=0.1 / 230, sm_rep=0):
    S = setup(g, data_dir, meter_frac, pmu_level, seed, voltage, sm_acc, sm_res, sm_rep)
    J = JaxFeeder(S)
    f, O, L, d = S["f"], S["O"], S["L"], S["d"]
    m, k, u, sh, vang = len(S["met"]), len(S["vbus"]), len(S["unm"]), S["share"], S["vang"]
    n_in = 2 * m + 2
    D = O.shape[1]
    vmd = d["vm"].reshape(-1, SPD, d["vm"].shape[1])
    xd = np.concatenate([d["P"], d["Q"]], 1).reshape(-1, SPD, 2 * L)  # true injections of all loads, MW / Mvar
    met_p, unm_p = S["met"], S["unm"]
    Od = O.reshape(-1, SPD, D)
    n_days = len(O) // SPD
    rng = np.random.default_rng(seed)
    lo = np.full(D, -np.inf)
    n_w = n_days // 7 - 1
    folds = [list(range(7 + 7 * w, 7 + 7 * (w + fold_weeks))) for w in range(0, n_w, fold_weeks)][:max_folds]
    U_fine = np.broadcast_to(np.linspace(0.0005, 0.9995, 1000)[:, None], (1000, D))
    H, nO = build_H(S)
    lin = lin_rows(S)
    pmu_b = S["vbus"] - 1  # buses with voltage data, in the non-root voltage vector
    oth_b = np.setdiff1d(np.arange(vmd.shape[2] - 1), pmu_b)
    dec_v = lambda x: jnp.abs(J.voltages(x))[1:]
    dec_o = lambda x: jnp.abs(J.voltages(x))[S["vbus"]]  # R3o: the observed buses only
    log = lambda s: print(s, flush=True)
    con_v, xz_v = jax.jit(jax.vmap(J.constraint)), jax.jit(jax.vmap(J.x_of_z))
    log(f"{g}: {m} metered of {L} loads, {u} unmetered; voltage {voltage} at {k} buses"
        f"{' with angles' if vang else ''}; arms {','.join(arms)}")

    def sampler(hon, Qk, yh, z, indep=False):
        """Re-centred QR + copula samples (independent columns if indep).
        Qk: (N, D, K), yh: (N, D), z: (N, S, D) -> (N, S, D)."""
        N, Sz, _ = z.shape
        zc = z.reshape(-1, D) if indep else z.reshape(-1, D) @ hon["L2q"].T
        u = emp_quantile(hon["u_sorted"], norm.cdf(zc)).reshape(N, Sz, D)
        mu = np.concatenate([qf_eval_b(Qk[i:i + 256], np.broadcast_to(hon["tau_fine"], (len(Qk[i:i + 256]),) +
                                                                     hon["tau_fine"].shape)).mean(1)
                             for i in range(0, N, 256)])
        return qf_eval_b(Qk, u) - mu[:, None] + yh[:, None]

    def lin_offset(yh_rows):
        """(N, D) point forecasts -> (N, 2k) offsets of the linearised PMU rows."""
        xb = expand(yh_rows[:, :n_in], S)
        Vb = f.solve(xb[:, :L], xb[:, L:], 1.0 + 0j, strict=False)
        Vv = Vb[:, S["vbus"]]
        return np.c_[(np.abs(Vv), np.angle(Vv)) if vang else (np.abs(Vv),)] - xb @ lin.T

    def t_rows(Zq, c):
        """WLS target rows of R3a for samples Zq (..., S, D) with linearisation offsets c (..., 2k)."""
        cc = c[..., None, :] if Zq.ndim == 3 else c
        return np.concatenate([Zq[..., :n_in], Zq[..., n_in:] - cc, Zq[..., [2 * m]] * sh, Zq[..., [2 * m + 1]] * sh], -1)

    def feats(Zq, yh, sdb, s):
        """Zq: (..., S, D), yh/sdb: (..., D), s: step(s) -> (..., S, 2D+2)."""
        a = 2 * np.pi * np.asarray(s, float) / SPD
        ctx = np.concatenate([(yh - muO) / sdO, np.stack([np.sin(a), np.cos(a)], -1)], -1)
        ctx = np.broadcast_to(ctx[..., None, :], Zq.shape[:-1] + (ctx.shape[-1],))
        return np.concatenate([(Zq - yh[..., None, :]) / sdb[..., None, :], ctx], -1)

    rows = []
    for fi, test_days in enumerate(folds):
        t0 = time.time()
        train_days = [x for x in range(7, 7 + 7 * n_w) if x not in test_days]
        # standardisation of the learned maps' context inputs (feats): training days only, never the test weeks
        muO, sdO = Od[train_days].reshape(-1, D).mean(0), Od[train_days].reshape(-1, D).std(0) + 1e-12
        _, yhat_te = point_forecast(O, train_days, test_days)
        hon = fit_honest(O, Od, train_days, lo, rng, keep=True)
        hon["tau_fine"] = emp_quantile(hon["u_sorted"], U_fine)  # fixed per fold
        r, blk_r = hon["r"], block_of(np.arange(len(hon["r"])) % SPD)
        sd_blk = np.stack([r[blk_r == b].std(0) for b in range(N_BLOCK)])
        # Keep zero spread for sampling, but avoid dividing by zero in the standardised features.
        scale_blk = np.where(sd_blk == 0, 1.0, sd_blk)
        Lg = chol(corr_lw((r / scale_blk[blk_r])[:, :n_in]))
        steps_r = np.arange(len(r)) % SPD
        rho_all, rho_mid = mean_corr(r[:, :m]), mean_corr(r[(steps_r >= MIDDAY.start) & (steps_r < MIDDAY.stop), :m])
        log(f"  fold {fi}: mean correlation of metered P errors {rho_all:.3f} (midday {rho_mid:.3f})")
        G_a = [gains(S, H, nO, r[blk_r == b], True) for b in range(N_BLOCK)]
        G_b = [gains(S, H, nO, r[blk_r == b], False) for b in range(N_BLOCK)] if "R3b" in arms else None
        # exact projection (R3e): same diagonal weights as R3a, standardised coordinates
        solvers = []
        for b in range(N_BLOCK if "R3e" in arms else 0):
            sd = r[blk_r == b].std(0) + 1e-12
            den = np.sqrt((sh ** 2).sum())
            sdz = jnp.asarray(np.r_[sd, sh * sd[2 * m] / den, sh * sd[2 * m + 1] / den])
            fs = (lambda sdz: (lambda zs: J.constraint(zs * sdz) / sdz[2 * m:D]))(sdz)
            solvers.append((make_solver(fs, len(sdz), n_iterations=n_it, jac=jac), np.asarray(sdz)))
        mq = fit_qr(Od, train_days)
        Q_te = predict_qr(mq, Od, test_days, lo)
        # ---- CRPS-trained map (R3c): bank of honest samples on the training days
        N = len(r)
        steps = np.arange(N) % SPD
        Zb = sampler(hon, hon["Qh"], hon["yh"], rng.standard_normal((N, s_train, D)))  # drawn even without R3c,
        # so that the test samples are the same for any choice of arms
        cb = lin_offset(hon["yh"])
        Tb = t_rows(Zb, cb)
        Xlin = np.empty(Tb.shape[:2] + (2 * L,))
        for bb in range(N_BLOCK):
            ib = block_of(steps) == bb
            Xlin[ib] = Tb[ib] @ G_a[bb].T
        Fb = feats(Zb, hon["yh"], scale_blk[block_of(steps)], steps)
        Yb = vmd[hon["day"], steps, 1:]
        va = np.where(np.isin(hon["day"], train_days[6::7]))[0]
        tr = np.setdiff1d(np.arange(N), va)
        if "R3c" in arms:
            net = CRPSManifoldMap(dec_v, Fb.shape[-1], 2 * L, Xlin.reshape(-1, 2 * L).std(0) + 1e-9, key=seed + fi)
            net.fit_crps(Fb, Xlin, Yb, tr, va, n_steps=n_steps, log=log)
        net_o = None
        if "R3o" in arms and k:
            Yo = Od[hon["day"], steps, n_in:n_in + k]  # the |V| readings, as the operator has them
            net_o = CRPSManifoldMap(dec_o, Fb.shape[-1], 2 * L, Xlin.reshape(-1, 2 * L).std(0) + 1e-9, key=seed + fi)
            net_o.fit_crps(Fb, Xlin, Yo, tr, va, n_steps=n_steps, log=log, name="R3o")
        t1 = time.time()
        vtr = vmd[train_days][:, :, 1:]
        thr_lo, thr_hi = np.quantile(vtr.min(-1), 0.05), np.quantile(vtr.max(-1), 0.95)
        viol = 0.0
        for di, day in enumerate(test_days):
            c_day = lin_offset(yhat_te[di])
            for s in range(SPD):
                v_true = vmd[day, s, 1:]
                yh, b = yhat_te[di, s], block_of(s)
                z = rng.standard_normal((Smp, D))
                Zq = sampler(hon, Q_te[di, s][None], yh[None], z[None])[0]
                Tq = t_rows(Zq, c_day[s])
                Xa = Tq @ G_a[b].T
                for arm in arms:
                    if arm == "B1":
                        X = expand(yh[:n_in] + sd_blk[b, :n_in] * (z[:, :n_in] @ Lg.T), S)
                    elif arm == "B2":
                        X = expand(Zq[:, :n_in], S)
                    elif arm == "B2i":
                        X = expand(sampler(hon, Q_te[di, s][None], yh[None], z[None], indep=True)[0][:, :n_in], S)
                    elif arm == "R3a":
                        X = Xa
                    elif arm == "R3b":
                        X = Tq @ G_b[b].T
                    elif arm == "R3e":
                        sol, sdz = solvers[b]
                        zhat = np.hstack([Zq, Zq[:, [2 * m]] * sh, Zq[:, [2 * m + 1]] * sh])
                        zp = np.asarray(sol(jnp.asarray(zhat / sdz))) * sdz
                        if s % 24 == 0:
                            viol = max(viol, float(np.abs(np.asarray(con_v(jnp.asarray(zp))) / sdz[2 * m:D]).max()))
                        X = np.asarray(xz_v(jnp.asarray(zp)))
                    elif arm == "R3c":
                        X = net.predict_coords(feats(Zq, yh, scale_blk[b], s), Xa)
                    else:  # R3o
                        X = Xa if net_o is None else net_o.predict_coords(feats(Zq, yh, scale_blk[b], s), Xa)
                    V = np.abs(f.solve(X[:, :L], X[:, L:], 1.0 + 0j, strict=False))[:, 1:]
                    feas = ~np.isnan(V).any(1)
                    V = V[feas]
                    cr = crps_samples(V, v_true)
                    x_true, Xf = xd[day, s], X[feas]
                    cx = crps_samples(Xf, x_true)
                    cx_tot = crps_samples(Xf[:, unm_p].sum(1, keepdims=True), x_true[unm_p].sum(keepdims=True))[0]
                    pit = (V < v_true).mean(0)
                    ql = qloss(V, v_true, QL)
                    rows.append(dict(
                        grid=g, fold=fi, day=day, step=s, arm=arm, infeasible=1 - feas.mean(),
                        crps_v=cr.mean(), crps_pmu=cr[pmu_b].mean() if k else np.nan, crps_other=cr[oth_b].mean(),
                        es_v=energy_score(V, v_true), vs_v=variogram_score(V, v_true),
                        rmse_v=np.sqrt(((V.mean(0) - v_true) ** 2).mean()),
                        cov50=np.mean((pit > 0.25) & (pit < 0.75)), cov90=np.mean((pit > 0.05) & (pit < 0.95)),
                        ql01=ql[0], ql05=ql[1], ql95=ql[2], ql99=ql[3],
                        crps_p_met=cx[met_p].mean(), crps_q_met=cx[L + met_p].mean(), crps_p_unm=cx[unm_p].mean(),
                        crps_q_unm=cx[L + unm_p].mean(), crps_p_unm_tot=cx_tot,
                        p_event=(V.min(1) < thr_lo).mean(), event=float(v_true.min() < thr_lo),
                        p_over=(V.max(1) > thr_hi).mean(), over=float(v_true.max() > thr_hi),
                        rho_all=rho_all, rho_mid=rho_mid,
                    ))
        log(f"  {g} fold {fi} done: fit {t1 - t0:.0f}s, test {time.time() - t1:.0f}s"
            + (f", R3e max constraint violation {viol:.1e} (sd units)" if "R3e" in arms else ""))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("grids", nargs="+")
    ap.add_argument("--data", default="data-summer3", help="data-summer2-scr42 = first study (repo loads)")
    ap.add_argument("--meter-frac", type=float, default=0.5)
    ap.add_argument("--pmu-level", default="20%")
    ap.add_argument("--fold-weeks", type=int, default=2)
    ap.add_argument("--samples", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-it", type=int, default=2, help="KKT solver iterations (2 matches 4 to ~1e-4 pu)")
    ap.add_argument("--jac", choices=["rev", "fwd"], default="rev", help="Jacobian mode of the KKT solver")
    ap.add_argument("--steps", type=int, default=1500, help="R3c training steps per fold")
    ap.add_argument("--s-train", type=int, default=64, help="honest samples per training instance for R3c")
    ap.add_argument("--max-folds", type=int, default=None)
    ap.add_argument("--arms", default=",".join(ARMS), help=f"comma-separated, from {','.join(ALL_ARMS)}")
    ap.add_argument("--voltage", default="pmu", choices=VOLTAGE, help="voltage data (see run_pobs.py)")
    ap.add_argument("--sm-acc", type=float, default=0.005,
                    help="smart-meter voltage: maximum gain error, fraction of the reading (3 sigma)")
    ap.add_argument("--sm-res", type=float, default=0.1 / 230, help="smart-meter voltage resolution, pu")
    ap.add_argument("--sm-rep", type=int, default=0, help="sm_noisy: realization of the meters' gain errors")
    ap.add_argument("--out", default="results6-jnlr")
    a = ap.parse_args()
    arms = a.arms.split(",")
    assert set(arms) <= set(ALL_ARMS), f"unknown arms {set(arms) - set(ALL_ARMS)}"
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    for g in a.grids:
        df = run_grid(g, a.samples, a.seed, a.data, a.meter_frac, a.pmu_level, a.fold_weeks, a.max_folds,
                      a.n_it, a.steps, a.s_train, a.jac, arms, a.voltage, a.sm_acc, a.sm_res,
                      a.sm_rep)
        df.to_parquet(out / f"{g}.parquet")
