"""Summer high-PV scenario on the repo's grids, with our own AC power-flow ground truth.

Loads: the repo's March-2024 loads are exact scalings of ETH/EKZ meters (correlation 1.0). We recover
each load's meter and P/Q scale factors and take the same meters over 2024-05-27 .. 2024-07-28 (9 weeks,
week 1 = lag history only). A meter with gaps in that window is replaced by the complete meter of the
same installation type whose March mean P is closest, rescaled to the original's March means.
PV: a random fraction of loads gets rooftop PV sized kWp = PV_FACTOR * (March mean P of the load),
power = kWp * 0.85 * a_i * GHI/1000, GHI = measured 10-min global radiation at the nearest MeteoSwiss
station (one station per feeder -> clouds shared by every PV on it), a_i ~ U(0.8, 1.05) for orientation.
Net P = load P - PV; Q from the meter (PV at unity power factor). Root voltage 1.0 pu.
Output: data-summer/<grid_id>.npz
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from pf import RadialFeeder

EXT = Path(__file__).resolve().parent.parent
STATION = {"Alps-Periurban": "mag", "Jura-Urban": "cdf", "Midlands-Urban": "ber", "Midlands-Rural": "kop"}
START, END = "2024-05-27", "2024-07-29"


def ghi_15min(station):
    df = pd.read_csv(EXT / "data-meteo" / f"smn_{station}_10min_2020-2029.csv", sep=";",
                     usecols=["reference_timestamp", "gre000z0"])
    t = pd.to_datetime(df.reference_timestamp, format="%d.%m.%Y %H:%M").dt.tz_localize("UTC")
    s = pd.Series(df.gre000z0.to_numpy(float), index=t - pd.Timedelta("10min"))  # label = interval start
    s = s["2024-05-20":"2024-08-05"].interpolate(limit=6)
    return s.resample("5min").ffill().resample("15min").mean().clip(lower=0)


def build(g, pen, pv_factor, seed):
    rng = np.random.default_rng(seed)
    z = np.load(EXT / "data-ekz" / "ekz_net.npz")
    P, Q, ids = z["P"], z["Q"], z["meter_ids"]
    ts = pd.to_datetime(z["timestamps"], utc=True)
    meta = pd.read_csv(EXT / "data-ekz" / "metadata.csv", sep=";", encoding="utf-8-sig").set_index("0_meter_id")
    f = RadialFeeder(EXT / "data" / "grid_topology" / Path(*g.split("__")))
    lp = pd.read_csv(EXT / "data" / "load_power" / Path(*g.split("__")).with_suffix(".csv"), parse_dates=["timestamp_utc"])
    t0 = lp.timestamp_utc.iloc[0]
    t0 = t0.tz_localize("UTC") if t0.tzinfo is None else t0
    i0, n = ts.get_loc(t0), len(lp)
    mar = slice(i0, i0 + n)
    w = (ts >= pd.Timestamp(START, tz="UTC")) & (ts < pd.Timestamp(END, tz="UTC"))
    okm = np.where(~np.isnan(P[mar]).any(0))[0]
    complete = ~np.isnan(P[w]).any(0) & ~np.isnan(Q[w]).any(0) & ~np.isnan(P[mar]).any(0)
    Ps = (P[mar][:, okm] - P[mar][:, okm].mean(0)) / (P[mar][:, okm].std(0) + 1e-9)
    loadP, loadQ, info = [], [], []
    for lid in f.load_ids:
        x = lp[f"load_{lid}_p_mw"].to_numpy() * 1e3
        q = lp[f"load_{lid}_q_mvar"].to_numpy() * 1e3
        k = okm[(((x - x.mean()) / (x.std() + 1e-9)) @ Ps / n).argmax()]
        k_use, replaced = k, False
        if not complete[k]:
            typ = meta.loc[ids[k], "0_installation_type"]
            cand = np.where(complete & (meta.reindex(ids)["0_installation_type"].to_numpy() == typ))[0]
            k_use = cand[np.abs(np.nanmean(P[mar][:, cand], 0) - np.nanmean(P[mar][:, k])).argmin()]
            replaced = True
        sP = x.mean() / P[mar][:, k_use].mean()
        sQ = q.mean() / Q[mar][:, k_use].mean() if abs(Q[mar][:, k_use].mean()) > 1e-6 else 1.0
        loadP.append(sP * P[w][:, k_use]); loadQ.append(sQ * Q[w][:, k_use])
        info.append(dict(load=lid, meter=ids[k], meter_used=ids[k_use], replaced=replaced, sP=sP, sQ=sQ, mean_mar_kw=x.mean()))
    loadP, loadQ = np.stack(loadP, 1), np.stack(loadQ, 1)  # kW, kvar
    info = pd.DataFrame(info)
    ghi = (ghi_15min(STATION[g.split("__")[1]]).reindex(ts[w]).interpolate().fillna(0).to_numpy() if pen > 0
           else np.zeros(w.sum()))  # loads-only builds (build_summer2) need no station
    has_pv = rng.random(len(info)) < pen
    kwp = np.where(has_pv, pv_factor * np.maximum(info.mean_mar_kw.to_numpy(), 0.1), 0.0)
    a = rng.uniform(0.8, 1.05, len(info))
    pv = (ghi[:, None] / 1000.0) * 0.85 * a * kwp  # kW
    Pnet, Qnet = (loadP - pv) / 1e3, loadQ / 1e3  # MW, Mvar
    V = f.solve(Pnet, Qnet, 1.0 + 0j)
    info = info.assign(has_pv=has_pv, kwp=kwp, orient=a)
    return dict(P=Pnet, Q=Qnet, load_P=loadP / 1e3, pv_P=pv / 1e3, ghi=ghi, vm=np.abs(V), va=np.degrees(np.angle(V)),
                timestamps=ts[w].astype("int64"), bus_ids=np.array(f.bus_ids)), info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("grids", nargs="+")
    ap.add_argument("--pen", type=float, default=0.5)
    ap.add_argument("--pv-factor", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = EXT / "data-summer"
    out.mkdir(exist_ok=True)
    for g in a.grids:
        d, info = build(g, a.pen, a.pv_factor, a.seed)
        np.savez(out / f"{g}.npz", **d)
        info.to_csv(out / f"{g}_loads.csv", index=False)
        vm = d["vm"][:, 1:]
        print(f"{g}: replaced {info.replaced.sum()}/{len(info)} meters, PV on {info.has_pv.sum()} loads, "
              f"{info.kwp.sum():.0f} kWp vs peak load {d['load_P'].sum(1).max()*1e3:.0f} kW; "
              f"min net feeder P {d['P'].sum(1).min()*1e3:.0f} kW; |V| range [{vm.min():.3f}, {vm.max():.3f}], "
              f"steps with max|V|>1.03: {(vm.max(1) > 1.03).mean():.3f}, min|V|<0.97: {(vm.min(1) < 0.97).mean():.3f}")
