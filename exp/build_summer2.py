"""Summer high-PV scenario, version 2: physical PV model, 3 random orientations, sizing by self-consumption,
and weather inputs for the forecaster.

Loads (--loads ekz, default): real EKZ residential meters, several per building, calibrated to the grid's
  design peak (assign_loads.buildings); each load of the grid is one building = sum of its households' P and Q.
  Grids whose buildings cannot hold one household each are skipped. Output in data-summer3/.
  (--loads repo: the first study's loads, i.e. build_summer.py: repo loads -> recovered ETH/EKZ meters, rescaled.)
PV: exactly round(pen x L) buildings, chosen at random with a seed from the grid id (--loads repo: independent
  coin flips with the same seed for every grid, as in the first study). The choice is nested across --pen: each
  level adds buildings to the level below, and --pen 0.5 reproduces data-summer3. A building keeps its
  orientation and kWp at every level.
PV truth: pvlib, from measured 10-min global radiation (Erbs split into direct/diffuse), air temperature and wind at the nearest
  MeteoSwiss station (station A): Hay-Davies transposition, Faiman cell temperature, PVWatts DC with
  gamma = -0.37 %/K, 14 % system losses. Three orientations (azimuth ~ U(90, 270), tilt ~ U(10, 45)) are
  drawn once per grid; each PV system gets one of them at random.
Sizing: each PV building gets the kWp at which its own annual (2023) self-consumption ratio
  SCR = sum(min(load, PV)) / sum(PV) equals --scr (bisection), simulated with its own 2023 load and its
  orientation. --rule kwp_per_mwh uses 1 kWp per MWh of annual consumption instead.
Forecaster inputs (exo): "current" weather at a second, nearby station B (a proxy for a weather forecast:
  right time, wrong place): AC power per kWp for canonical east/south/west 30-degree planes, and air
  temperature. Root voltage 1.0 pu.
Output: <out>/<grid_id>.npz (+ _loads.csv; ekz also _meters.csv)
"""
import argparse
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pvlib

import assign_loads as al
import build_summer as b1
from nested import nested_choice
from pf import RadialFeeder
from stations import stations_for

EXT = b1.EXT
FIRST = {"LV__Alps-Periurban__5238-11_1_3_grid", "LV__Jura-Urban__6421-119_0_3_grid",
         "LV__Midlands-Urban__351-277_0_6_grid", "LV__Midlands-Rural__980-3_0_3_grid"}
TRUTH = {"Alps-Periurban": "mag", "Jura-Urban": "cdf", "Midlands-Urban": "ber", "Midlands-Rural": "kop"}
FCST = {"Alps-Periurban": "otl", "Jura-Urban": "chm", "Midlands-Urban": "mub", "Midlands-Rural": "wyn"}
LOC = {"Alps-Periurban": (46.1182, 8.9243), "Jura-Urban": (47.1358, 6.8506),
       "Midlands-Urban": (46.9353, 7.4388), "Midlands-Rural": (47.1989, 7.6767)}


def meteo_15min(station, start="2023-01-01", end="2024-08-05"):
    cols = ["gre000z0", "tre200s0", "fkl010z0"]  # diffuse is not needed (Erbs split below)
    df = pd.read_csv(EXT / "data-meteo" / f"smn_{station}_10min_2020-2029.csv", sep=";",
                     usecols=["reference_timestamp"] + cols)
    t = pd.to_datetime(df.reference_timestamp, format="%d.%m.%Y %H:%M").dt.tz_localize("UTC")
    df = df[cols].set_axis(t - pd.Timedelta(minutes=10)).loc[start:end].astype(float).interpolate(limit=6)
    out = df.resample("5min").ffill().resample("15min").mean()
    out.columns = ["ghi", "temp", "wind"]
    for c in ["ghi", "wind"]:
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


def loads_repo(g, seed):
    """First study: one rescaled meter per load (build_summer.py). -> P kW, Q kvar (T, L), summer timestamps,
    2023 P kW (T23, L), per-load info, None."""
    d0, info = b1.build(g, 0.0, 0.0, seed)  # loads only (no PV)
    P, _, ids, ts = al.store()
    col = {m: i for i, m in enumerate(ids)}
    y23 = (ts >= pd.Timestamp("2023-01-01", tz="UTC")) & (ts < pd.Timestamp("2024-01-01", tz="UTC"))
    P23 = np.stack([info.sP[i] * P[y23, col[m]] for i, m in enumerate(info.meter_used)], 1).astype(float)
    return d0["load_P"] * 1e3, d0["Q"] * 1e3, pd.to_datetime(d0["timestamps"], utc=True), P23, info, None


def loads_ekz(g, seed):
    """Households per building, calibrated to the design peak (assign_loads). Same outputs as loads_repo, plus the
    meters table."""
    meters, nh, D = al.buildings(g, seed)
    L = len(nh)
    Pm, Qm, ts = al.series(meters, *al.SUMMER)
    agg = lambda X: al.aggregate(X, meters.bld.to_numpy(), L)
    by = meters.groupby("bld")
    f = RadialFeeder(EXT / "data" / "grid_topology" / Path(*g.split("__")))
    info = pd.DataFrame(dict(load=f.load_ids, n_hh=nh, n_sfh=by.sfh.sum().to_numpy(), n_hp=by.hp.sum().to_numpy(),
                             design_kw=al.nominal(g)))
    return agg(Pm), agg(Qm), ts, agg(al.series23(meters)), info, meters


def build(g, pen, scr_target, rule, seed, loads="ekz"):
    # ekz: draws seeded by the grid id, so grids differ in PV layout and orientations; repo (first study): the
    # original stream, the same for every grid, kept for reproducibility
    rng = np.random.default_rng([zlib.crc32(g.encode()), seed] if loads == "ekz" else seed)
    region = g.split("__")[1]
    if g in FIRST:  # fixed table of the first study (same choice as the rule in stations.py)
        sA, sB, (lat, lon) = TRUTH[region], FCST[region], LOC[region]
    else:
        sA, sB, lat, lon = stations_for(g)
    loadP, loadQ, t_sum, P23, info, meters = (loads_ekz if loads == "ekz" else loads_repo)(g, seed)
    _, _, _, ts = al.store()
    y23 = (ts >= pd.Timestamp("2023-01-01", tz="UTC")) & (ts < pd.Timestamp("2024-01-01", tz="UTC"))
    mA, mB = meteo_15min(sA), meteo_15min(sB)
    orients = np.c_[rng.uniform(10, 45, 3), rng.uniform(90, 270, 3)]  # (tilt, azimuth)
    unitA = [pv_per_kwp(mA, lat, lon, t, a) for t, a in orients]
    if loads == "ekz":  # exactly round(pen * L) buildings, nested across --pen levels
        L = len(info)
        # The 50% draw of data-summer3 is always made, so the draws after it (orientation classes) and the 50%
        # level stay as in the main study; other levels add or remove buildings from it.
        base = rng.choice(L, int(round(0.5 * L)), replace=False)
        has_pv = np.zeros(L, bool)
        has_pv[nested_choice(L, base, int(round(pen * L)), [zlib.crc32(g.encode()), seed, 1])] = True
    else:  # first study: independent coin flips
        has_pv = rng.random(len(info)) < pen
    cls = rng.integers(0, 3, len(info))
    kwp = np.zeros(len(info))
    for i in np.where(has_pv)[0]:
        load23 = P23[:, i]
        if rule == "kwp_per_mwh":
            kwp[i] = np.nansum(np.maximum(load23, 0)) / 4 / 1000
        else:
            kwp[i] = size_for_scr(load23, unitA[cls[i]].reindex(ts[y23]).to_numpy(), scr_target)
    # station gaps in the summer window (none at the first study's stations): linear in time, at most 1 day
    unitS = [u.reindex(t_sum).interpolate(limit=96, limit_direction="both").to_numpy() for u in unitA]
    assert not any(np.isnan(u).any() for u in unitS), f"{g}: truth-station gap longer than a day"
    pv = np.stack([kwp[i] * unitS[cls[i]] for i in range(len(info))], 1)  # kW
    P, Q = (loadP - pv) / 1e3, loadQ / 1e3  # MW, Mvar
    f = RadialFeeder(EXT / "data" / "grid_topology" / Path(*g.split("__")))
    V = f.solve(P, Q, 1.0 + 0j)
    exo = np.stack([pv_per_kwp(mB, lat, lon, 30, az).reindex(t_sum).to_numpy() for az in (90, 180, 270)]
                   + [mB.temp.reindex(t_sum).to_numpy() / 30.0], 1)
    info = info.assign(has_pv=has_pv, kwp=kwp, orient=np.where(has_pv, cls, -1),
                       annual_mwh=np.nansum(np.maximum(P23, 0), 0) / 4000)
    d = dict(P=P, Q=Q, load_P=loadP / 1e3, pv_P=pv / 1e3, exo=np.nan_to_num(exo), vm=np.abs(V),
             va=np.degrees(np.angle(V)), timestamps=t_sum.asi8,
             bus_ids=np.array(f.bus_ids), orients=orients)
    return d, info, meters


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("grids", nargs="+")
    ap.add_argument("--pen", type=float, default=0.5)
    ap.add_argument("--scr", type=float, default=0.42)
    ap.add_argument("--rule", default="scr", choices=["scr", "kwp_per_mwh"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--loads", default="ekz", choices=["ekz", "repo"])
    ap.add_argument("--out", default=None, help="default data-summer3 (ekz) or data-summer2-scr42 (repo)")
    ap.add_argument("--dry", action="store_true", help="print statistics only")
    a = ap.parse_args()
    out = EXT / (a.out or {"ekz": "data-summer3", "repo": "data-summer2-scr42"}[a.loads])
    out.mkdir(exist_ok=True)
    grids = [x for g in a.grids for x in (Path(g).read_text().split() if g.endswith(".txt") else [g])]
    for g in grids:
        try:
            d, info, meters = build(g, a.pen, a.scr, a.rule, a.seed, a.loads)
        except ValueError as e:
            print(f"skipped: {e}", flush=True)
            continue
        pv = info[info.has_pv]
        vm = d["vm"][:, 1:]
        print(f"{g.split('__')[1]:15s} PV on {len(pv)}/{len(info)}: {pv.kwp.sum():6.0f} kWp "
              f"({(pv.kwp / pv.annual_mwh).median():.2f} kWp/MWh median), peak load {d['load_P'].sum(1).max()*1e3:4.0f} kW, "
              f"min feeder P {d['P'].sum(1).min()*1e3:5.0f} kW, |V| [{vm.min():.3f}, {vm.max():.3f}], "
              f">1.03: {(vm.max(1) > 1.03).mean():.3f}, <0.97: {(vm.min(1) < 0.97).mean():.3f}", flush=True)
        if not a.dry:
            np.savez(out / f"{g}.npz", **d)
            info.to_csv(out / f"{g}_loads.csv", index=False)
            if meters is not None:
                meters.to_csv(out / f"{g}_meters.csv", index=False)
