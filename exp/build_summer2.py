"""Summer high-PV scenario, version 2: physical PV model, 3 random orientations, sizing by self-consumption,
and weather inputs for the forecaster.

Loads: as build_summer.py (repo loads -> recovered ETH/EKZ meters, summer 2024, gaps replaced).
PV truth: pvlib, from measured 10-min global radiation (Erbs split into direct/diffuse), air temperature and wind at the nearest
  MeteoSwiss station (station A): Hay-Davies transposition, Faiman cell temperature, PVWatts DC with
  gamma = -0.37 %/K, 14 % system losses. Three orientations (azimuth ~ U(90, 270), tilt ~ U(10, 45)) are
  drawn once per grid; each PV system gets one of them at random.
Sizing: each PV household gets the kWp at which its own annual (2023) self-consumption ratio
  SCR = sum(min(load, PV)) / sum(PV) equals --scr (bisection), simulated with its own 2023 load and its
  orientation. --rule kwp_per_mwh uses 1 kWp per MWh of annual consumption instead.
Forecaster inputs (exo): "current" weather at a second, nearby station B (a proxy for a weather forecast:
  right time, wrong place): AC power per kWp for canonical east/south/west 30-degree planes, and air
  temperature. Root voltage 1.0 pu.
Output: data-summer2/<grid_id>.npz (+ _loads.csv)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pvlib

import build_summer as b1
from pf import RadialFeeder

EXT = b1.EXT
TRUTH = {"Alps-Periurban": "mag", "Jura-Urban": "cdf", "Midlands-Urban": "ber", "Midlands-Rural": "kop"}
FCST = {"Alps-Periurban": "otl", "Jura-Urban": "chm", "Midlands-Urban": "mub", "Midlands-Rural": "wyn"}
LOC = {"Alps-Periurban": (46.1182, 8.9243), "Jura-Urban": (47.1358, 6.8506),
       "Midlands-Urban": (46.9353, 7.4388), "Midlands-Rural": (47.1989, 7.6767)}


def meteo_15min(station, start="2023-01-01", end="2024-08-05"):
    cols = ["gre000z0", "ods000z0", "tre200s0", "fkl010z0"]
    df = pd.read_csv(EXT / "data-meteo" / f"smn_{station}_10min_2020-2029.csv", sep=";",
                     usecols=["reference_timestamp"] + cols)
    t = pd.to_datetime(df.reference_timestamp, format="%d.%m.%Y %H:%M").dt.tz_localize("UTC")
    df = df[cols].set_axis(t - pd.Timedelta(minutes=10)).loc[start:end].astype(float).interpolate(limit=6)
    out = df.resample("5min").ffill().resample("15min").mean()
    out.columns = ["ghi", "dhi", "temp", "wind"]
    out["dhi"] = np.minimum(out.dhi, out.ghi)
    for c in ["ghi", "dhi", "wind"]:
        out[c] = out[c].clip(lower=0)
    return out


def pv_per_kwp(m, lat, lon, tilt, az):
    """AC kW per kWp at 15-min resolution (interval-start labels)."""
    mid = m.index + pd.Timedelta(minutes=7.5)
    sp = pvlib.solarposition.get_solarposition(mid, lat, lon)
    zen = sp.apparent_zenith.to_numpy()
    # diffuse is missing at several stations: split GHI with the Erbs model everywhere, for consistency
    sp_dec = pvlib.irradiance.erbs(m.ghi.to_numpy(), sp.zenith.to_numpy(), mid)
    dni, dhi = np.nan_to_num(sp_dec["dni"]).clip(0, 1100), np.nan_to_num(sp_dec["dhi"]).clip(0)
    poa = pvlib.irradiance.get_total_irradiance(
        tilt, az, zen, sp.azimuth.to_numpy(), dni, m.ghi.to_numpy(), dhi,
        dni_extra=pvlib.irradiance.get_extra_radiation(mid).to_numpy(), model="haydavies")["poa_global"]
    poa = np.nan_to_num(np.asarray(poa, float)).clip(0)
    tcell = pvlib.temperature.faiman(poa, m.temp.to_numpy(), m.wind.to_numpy())
    return pd.Series(0.86 * pvlib.pvsystem.pvwatts_dc(poa, tcell, 1.0, -0.0037), index=m.index).clip(lower=0)


def size_for_scr(load, unit, target):
    ok = ~np.isnan(load) & ~np.isnan(unit)
    h, u = np.maximum(load[ok], 0), unit[ok]
    scr = lambda k: np.minimum(h, k * u).sum() / (k * u).sum()
    lo, hi = 1e-3, 200.0
    for _ in range(60):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if scr(mid) > target else (lo, mid)
    return np.sqrt(lo * hi)


def build(g, pen, scr_target, rule, seed):
    rng = np.random.default_rng(seed)
    region = g.split("__")[1]
    lat, lon = LOC[region]
    d0, info = b1.build(g, 0.0, 0.0, seed)  # loads only (no PV)
    z = np.load(EXT / "data-ekz" / "ekz_net.npz")
    ts = pd.to_datetime(z["timestamps"], utc=True)
    col = {m: i for i, m in enumerate(z["meter_ids"])}
    y23 = (ts >= pd.Timestamp("2023-01-01", tz="UTC")) & (ts < pd.Timestamp("2024-01-01", tz="UTC"))
    mA, mB = meteo_15min(TRUTH[region]), meteo_15min(FCST[region])
    t_sum = pd.to_datetime(d0["timestamps"], utc=True)
    orients = np.c_[rng.uniform(10, 45, 3), rng.uniform(90, 270, 3)]  # (tilt, azimuth)
    unitA = [pv_per_kwp(mA, lat, lon, t, a) for t, a in orients]
    has_pv = rng.random(len(info)) < pen
    cls = rng.integers(0, 3, len(info))
    kwp = np.zeros(len(info))
    for i in np.where(has_pv)[0]:
        load23 = info.sP[i] * z["P"][y23, col[info.meter_used[i]]]
        if rule == "kwp_per_mwh":
            kwp[i] = np.nansum(np.maximum(load23, 0)) / 4 / 1000
        else:
            kwp[i] = size_for_scr(load23, unitA[cls[i]].reindex(ts[y23]).to_numpy(), scr_target)
    pv = np.stack([kwp[i] * unitA[cls[i]].reindex(t_sum).to_numpy() for i in range(len(info))], 1)  # kW
    P = d0["load_P"] - pv / 1e3
    f = RadialFeeder(EXT / "data" / "grid_topology" / Path(*g.split("__")))
    V = f.solve(P, d0["Q"], 1.0 + 0j)
    exo = np.stack([pv_per_kwp(mB, lat, lon, 30, az).reindex(t_sum).to_numpy() for az in (90, 180, 270)]
                   + [mB.temp.reindex(t_sum).to_numpy() / 30.0], 1)
    info = info.assign(has_pv=has_pv, kwp=kwp, orient=np.where(has_pv, cls, -1),
                       annual_mwh=[np.nansum(np.maximum(info.sP[i] * z["P"][y23, col[m]], 0)) / 4000
                                   for i, m in enumerate(info.meter_used)])
    d = dict(P=P, Q=d0["Q"], load_P=d0["load_P"], pv_P=pv / 1e3, exo=np.nan_to_num(exo), vm=np.abs(V),
             va=np.degrees(np.angle(V)), timestamps=d0["timestamps"], bus_ids=d0["bus_ids"], orients=orients)
    return d, info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("grids", nargs="+")
    ap.add_argument("--pen", type=float, default=0.5)
    ap.add_argument("--scr", type=float, default=0.42)
    ap.add_argument("--rule", default="scr", choices=["scr", "kwp_per_mwh"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data-summer2-scr42")
    ap.add_argument("--dry", action="store_true", help="print statistics only")
    a = ap.parse_args()
    out = EXT / a.out
    out.mkdir(exist_ok=True)
    for g in a.grids:
        d, info = build(g, a.pen, a.scr, a.rule, a.seed)
        pv = info[info.has_pv]
        vm = d["vm"][:, 1:]
        print(f"{g.split('__')[1]:15s} PV on {len(pv)}/{len(info)}: {pv.kwp.sum():6.0f} kWp "
              f"({(pv.kwp / pv.annual_mwh).median():.2f} kWp/MWh median), peak load {d['load_P'].sum(1).max()*1e3:4.0f} kW, "
              f"min feeder P {d['P'].sum(1).min()*1e3:5.0f} kW, |V| [{vm.min():.3f}, {vm.max():.3f}], "
              f">1.03: {(vm.max(1) > 1.03).mean():.3f}, <0.97: {(vm.min(1) < 0.97).mean():.3f}", flush=True)
        if not a.dry:
            np.savez(out / f"{g}.npz", **d)
            info.to_csv(out / f"{g}_loads.csv", index=False)
