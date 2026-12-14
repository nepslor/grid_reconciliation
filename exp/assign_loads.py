"""Realistic loads from real EKZ residential meters, calibrated to the design peak of the Swiss-PDGs grids.

Pool: Apartment and Single-family-house meters that are complete over the summer window (2024-05-27 .. 07-28,
P and Q) and >= 90% complete over 2023 (needed for PV sizing and the peak curve), with no PV (no max net
injection recorded and never net-negative). Draws are stratified by dwelling type x heat pump, so every grid
gets the pool's shares (about 26% single-family houses, 11% heat pumps); within each stratum meters are drawn
at random without replacement, with a seed derived from the grid id.

Calibration (Swiss-PDGs, Oneto et al., TechRxiv 24607662, Sec. 2.3 and 3): each building's nominal p_mw is its
share of a top-down demand map, after simultaneity factors, and the cables were sized so that this loading
keeps every node within 3% voltage drop. Only the grid total is a validated figure, so the number of
households N is set at grid level: N is the n at which the expected 2023 coincident peak of n pool meters,
peak_curve(n), equals the grid's design peak D = sum of p_mw. N is split over buildings in proportion to
p_mw, at least one household each. A grid is inconsistent when one household per building already exceeds the
design peak (peak_curve(n_load) > D): its buildings are nearly empty in the source map and cannot be populated
honestly.
"""
import zlib
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

EXT = Path(__file__).resolve().parent.parent
SUMMER = ("2024-05-27", "2024-07-29")
Y23 = ("2023-01-01", "2024-01-01")
CURVE_N = np.unique(np.r_[1:21, np.geomspace(20, 1000, 30).round().astype(int)])


@lru_cache(None)
def store():
    z = np.load(EXT / "data-ekz" / "ekz_net.npz")
    return z["P"], z["Q"], z["meter_ids"], pd.to_datetime(z["timestamps"], utc=True)


def _win(ts, a, b):
    return (ts >= pd.Timestamp(a, tz="UTC")) & (ts < pd.Timestamp(b, tz="UTC"))


@lru_cache(None)
def pool():
    """DataFrame of eligible meters: col (index into the store), meter_id, sfh, hp, ewh, ev."""
    P, Q, ids, ts = store()
    m = pd.read_csv(EXT / "data-ekz" / "metadata.csv", sep=";", encoding="utf-8-sig").set_index("0_meter_id").reindex(ids)
    w, y23 = _win(ts, *SUMMER), _win(ts, *Y23)
    complete = ~np.isnan(P[w]).any(0) & ~np.isnan(Q[w]).any(0) & ((~np.isnan(P[y23])).mean(0) > 0.9)
    res = m["0_installation_type"].isin(["Apartment", "Single-family house"]).to_numpy()
    pv = m["0_max_net_injection"].notna().to_numpy() | (np.nanmin(P[w | y23], 0) < -0.05)
    ok = np.where(complete & res & ~pv)[0]
    mm = m.iloc[ok]
    return pd.DataFrame(dict(col=ok, meter_id=ids[ok], sfh=(mm["0_installation_type"] == "Single-family house").to_numpy(),
                             hp=mm["1_hp"].to_numpy(bool), ewh=mm["1_ewh"].to_numpy(bool), ev=mm["1_ev"].to_numpy(bool)))


@lru_cache(None)
def p23():
    """(T, n_pool) 2023 active power of the pool in kW, gaps (< 10% per meter) filled with the meter's mean
    for the same quarter-hour of the week."""
    P, _, _, ts = store()
    y = _win(ts, *Y23)
    t = ts[y]
    df = pd.DataFrame(P[y][:, pool().col])
    slot = (t.dayofweek * 96 + t.hour * 4 + t.minute // 15).to_numpy()
    return df.fillna(df.groupby(slot).transform("mean")).to_numpy(np.float32)


def _strat(rng, n):
    """n pool row labels stratified by (sfh, hp), largest-remainder allocation, in random order."""
    p = pool()
    strata = p.groupby(["sfh", "hp"]).groups
    share = {k: len(v) / len(p) for k, v in strata.items()}
    cnt = {k: int(np.floor(n * s)) for k, s in share.items()}
    for k in sorted(share, key=lambda k: -(n * share[k] - cnt[k]))[:n - sum(cnt.values())]:
        cnt[k] += 1
    rows = np.concatenate([rng.choice(np.asarray(strata[k]), cnt[k], replace=False) for k in strata if cnt[k]])
    return rng.permutation(rows)


def draw(g, n, seed=0):
    """n meters for grid g, stratified by (sfh, hp) -> pool rows (DataFrame; prow = position in the pool)."""
    rng = np.random.default_rng([zlib.crc32(g.encode()), seed])
    idx = _strat(rng, n)
    return pool().loc[idx].assign(prow=idx).reset_index(drop=True)


@lru_cache(None)
def peak_curve(draws=2000, seed=12345):
    """Expected 2023 coincident peak (kW) of n random pool meters, Monte Carlo for n in CURVE_N -> (n, mean kW,
    sd kW over draws). Simple random draws give the pool mix in expectation. Cached in data-ekz/."""
    fn = EXT / "data-ekz" / f"peak_curve_d{draws}_s{seed}.csv"
    if fn.exists():
        c = pd.read_csv(fn)
        if np.array_equal(c.n.to_numpy(), CURVE_N):
            return c.n.to_numpy(), c.peak_kw.to_numpy(), c.sd_kw.to_numpy()
    X, rng = p23(), np.random.default_rng(seed)
    mu, sd = [], []
    for n in CURVE_N:
        S = np.zeros((X.shape[1], draws), np.float32)
        for j in range(draws):
            S[rng.choice(X.shape[1], n, replace=False), j] = 1.0
        pk = (X @ S).max(0)
        mu.append(pk.mean()); sd.append(pk.std())
    pd.DataFrame(dict(n=CURVE_N, peak_kw=mu, sd_kw=sd)).to_csv(fn, index=False)
    return CURVE_N, np.array(mu), np.array(sd)


@lru_cache(None)
def _curve():
    n, pk, _ = peak_curve()
    return np.log(n), np.log(np.maximum.accumulate(pk))  # monotone (Monte Carlo error is ~1% at 2000 draws)


def peak_of(n):
    """Expected coincident annual peak (kW) of n households (log-log interpolation of peak_curve)."""
    ln, lp = _curve()
    return float(np.exp(np.interp(np.log(n), ln, lp)))


def households_for(D_kw):
    """Household count whose expected coincident peak equals D_kw (inverse interpolation, rounded)."""
    ln, lp = _curve()
    return max(1, int(round(np.exp(np.interp(np.log(D_kw), lp, ln)))))


def split(p_kw, N):
    """N households over buildings in proportion to p_kw, at least one each (sequential largest deficit)."""
    p = np.maximum(np.asarray(p_kw, float), 0)
    n = np.ones(len(p), int)
    t = N * p / p.sum()
    for _ in range(N - len(p)):
        n[np.argmax(t - n)] += 1
    return n


def nominal(g):
    """Design demand per load of grid g (kW), in the RadialFeeder load order."""
    from pf import RadialFeeder
    topo = EXT / "data" / "grid_topology" / Path(*g.split("__"))
    f = RadialFeeder(topo)
    return pd.read_csv(topo / "loads.csv").set_index("load").loc[f.load_ids].p_mw.to_numpy() * 1e3


def consistency(g, p_kw=None):
    """(design peak D kW, expected peak of one household per building kW, n_load): consistent if 2nd <= 1st."""
    p = nominal(g) if p_kw is None else p_kw
    return float(p.sum()), peak_of(len(p)), len(p)


def buildings(g, seed=0):
    """Households for grid g: (meters DataFrame with column bld = load position, households per load, D kW).
    Raises ValueError for an inconsistent grid."""
    p = nominal(g)
    D, pk1, L = consistency(g, p)
    if pk1 > D:
        raise ValueError(f"{g}: one household per building peaks at {pk1:.0f} kW > design peak {D:.0f} kW")
    N = max(households_for(D), L)
    nh = split(p, N)
    rows = draw(g, N, seed).assign(bld=np.repeat(np.arange(L), nh))
    return rows, nh, D


def series(rows, start, end):
    """P, Q (T, n) in kW / kvar of the drawn meters over [start, end), and the timestamps."""
    P, Q, _, ts = store()
    w = _win(ts, start, end)
    return P[w][:, rows.col].astype(float), Q[w][:, rows.col].astype(float), ts[w]


def series23(rows):
    """(T23, n) gap-filled 2023 P (kW) of the drawn meters."""
    return p23()[:, rows.prow.to_numpy()].astype(float)


def aggregate(X, bld, L):
    """Sum meter columns of X (T, n) into buildings -> (T, L)."""
    M = np.zeros((len(bld), L))
    M[np.arange(len(bld)), bld] = 1.0
    return X @ M
