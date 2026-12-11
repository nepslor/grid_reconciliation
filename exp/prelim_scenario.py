"""Preliminary analysis of a summer-PV scenario (no probabilistic arms): PV size and energy, reverse flow,
voltage stress, and the point forecaster's error structure with and without weather inputs."""
import sys
import numpy as np
import pandas as pd
from scipy.stats import skew
import run_arms as ra
from run_arms3 import load_summer, SPD

GRIDS = ["LV__Alps-Periurban__5238-11_1_3_grid", "LV__Jura-Urban__6421-119_0_3_grid",
         "LV__Midlands-Urban__351-277_0_6_grid", "LV__Midlands-Rural__980-3_0_3_grid"]
rows = []
for sc in sys.argv[1:]:
    for g in GRIDS:
        d = np.load(f"../{sc}/{g}.npz")
        info = pd.read_csv(f"../{sc}/{g}_loads.csv")
        f, Y, vm = load_summer(g, sc)
        E = ra.EXO
        L = Y.shape[1] // 2
        pv, lp = d["pv_P"], d["load_P"]
        pvl = np.where(info.has_pv)[0]
        scr = np.minimum(np.maximum(lp[:, pvl], 0), pv[:, pvl]).sum() / pv[:, pvl].sum()
        feeder = d["P"].sum(1)
        v = vm[:, 1:]
        # point-forecast errors on all 8 weeks (2-week blocks as test, rest as train), with weather inputs
        Yd = Y.reshape(-1, SPD, Y.shape[1])
        R, VR = [], []
        for w in range(4):
            te = list(range(7 + 14 * w, 21 + 14 * w)); tr = [x for x in range(7, 63) if x not in te]
            _, yh = ra.point_forecast(Y, tr, te)
            R.append(Yd[te] - yh)
            vh = np.abs(f.solve(yh.reshape(-1, Y.shape[1])[:, :L], yh.reshape(-1, Y.shape[1])[:, L:], 1.0 + 0j))[:, 1:]
            VR.append(vm.reshape(-1, SPD, vm.shape[1])[te].reshape(-1, vm.shape[1])[:, 1:] - vh)
        R, VR = np.concatenate(R), np.concatenate(VR)
        mid = R[:, 36:64]  # 09:00-16:00 UTC
        iu = np.triu_indices(len(pvl), 1)
        corr_pv = np.corrcoef(mid[..., pvl].reshape(-1, len(pvl)).T)[iu].mean()
        nopv = np.setdiff1d(np.arange(L), pvl)
        corr_nopv = np.corrcoef(R[..., nopv].reshape(-1, len(nopv)).T)[np.triu_indices(len(nopv), 1)].mean()
        VRd = VR.reshape(-1, SPD, VR.shape[1])
        rows.append({
            "scenario": sc.split("-")[-1], "grid": g.split("__")[1],
            "kWp": pv.max(0).sum() and info.kwp.sum(), "kWp/MWh": (info.kwp[pvl] / info.annual_mwh[pvl]).median(),
            "PV/load energy": pv.sum() / np.maximum(lp, 0).sum(), "summer SCR": scr,
            "reverse-flow steps": (feeder < 0).mean(), "min feeder kW": feeder.min() * 1e3,
            "V min": v.min(), "V max": v.max(), ">1.03": (v.max(1) > 1.03).mean(), "<0.97": (v.min(1) < 0.97).mean(),
            "corr midday err PV loads": corr_pv, "corr err non-PV": corr_nopv,
            "V err skew night": np.median(skew(VRd[:, list(range(0, 24)) + list(range(80, 96))].reshape(-1, VR.shape[1]), 0)),
            "V err skew midday": np.median(skew(VRd[:, 36:64].reshape(-1, VR.shape[1]), 0)),
            "V err sd midday/night": VRd[:, 36:64].std() / VRd[:, list(range(0, 24)) + list(range(80, 96))].std(),
        })
print(pd.DataFrame(rows).round(3).to_markdown(index=False))
