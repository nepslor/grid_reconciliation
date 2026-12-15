"""Are 15-min average voltages consistent with the power flow at 15-min average injections?

The scenario data (build_summer2.py) solves one power flow per 15-min step on the interval-average P and Q (the
EKZ meters record 15-min energy), so its voltages are consistent with the averaged injections by construction.
Real sensors see fluctuations within the interval. This stress test splits every 15-min step into K sub-steps:
- each building's load (P and Q) is scaled by an independent gamma factor (mean 1, coefficient of variation cv_load);
- PV is scaled by one gamma factor per feeder (cv_pv), like a passing cloud.
Factors are rescaled so the interval mean is exact. It then compares, at every non-root bus:
  avg gap:      mean over sub-steps of |V(P_k)|  -  |V(mean P)|   (an averaging sensor vs our assumption; 2nd order)
  snapshot gap: |V(P_0)|  -  |V(mean P)|                         (one unaveraged reading; 1st order)
The variability model is assumed: there is no sub-15-min load data to calibrate it.

usage: python check_averaging.py [GRID ...] [--data data-summer3] [--k 15]
"""
import argparse
from pathlib import Path

import numpy as np

from pf import RadialFeeder

EXT = Path(__file__).resolve().parent.parent
LEVELS = {"moderate": (0.3, 0.2), "extreme": (1.0, 0.5)}  # (cv_load, cv_pv)


def fluct(rng, cv, shape):
    """Gamma factors with mean 1 and coefficient of variation cv, rescaled to mean exactly 1 over axis 0."""
    w = rng.gamma(1 / cv ** 2, cv ** 2, shape)
    return w / w.mean(0, keepdims=True)


def gaps(g, data, K, cv_load, cv_pv, seed=0):
    d = np.load(EXT / data / f"{g}.npz")
    f = RadialFeeder(EXT / "data" / "grid_topology" / Path(*g.split("__")))
    load, pv, Q = d["load_P"], d["pv_P"], d["Q"]
    V0 = np.abs(f.solve(load - pv, Q, 1.0 + 0j))[:, 1:]
    rng = np.random.default_rng(seed)
    T, L = load.shape
    wl, wp = fluct(rng, cv_load, (K, T, L)), fluct(rng, cv_pv, (K, T, 1))
    Vs = np.stack([np.abs(f.solve(load * wl[k] - pv * wp[k], Q * wl[k], 1.0 + 0j, strict=False))[:, 1:]
                   for k in range(K)])
    return np.abs(Vs.mean(0) - V0), np.abs(Vs[0] - V0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("grids", nargs="*", default=["LV__Jura-Periurban__6413-2_0_4_grid", "LV__Midlands-Rural__4282-8_0_4_grid"])
    ap.add_argument("--data", default="data-summer3")
    ap.add_argument("--k", type=int, default=15, help="sub-steps per 15-min interval")
    a = ap.parse_args()
    print("gaps in 1e-4 pu over all non-root buses and summer steps")
    for g in a.grids:
        for name, (cl, cp) in LEVELS.items():
            avg, snap = gaps(g, a.data, a.k, cl, cp)
            print(f"{g:42s} {name:8s} (load CV {cl}, PV CV {cp}): avg gap p99 {np.quantile(avg, .99) * 1e4:5.2f}, "
                  f"max {avg.max() * 1e4:5.2f} | snapshot gap p99 {np.quantile(snap, .99) * 1e4:6.1f}, "
                  f"max {snap.max() * 1e4:6.1f}", flush=True)
