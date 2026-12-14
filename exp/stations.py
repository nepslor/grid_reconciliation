"""Weather stations for a grid: the two nearest MeteoSwiss SwissMetNet stations with complete data.

Grid location = mean of its bus coordinates (LV95). Candidates are taken in order of distance; a station
qualifies if global radiation, air temperature and wind cover >= 95% of 2023-01-01 .. 2024-08-05 (the
sizing year and the summer window). The nearest qualifying station drives the PV truth (station A), the
second nearest the forecaster's weather inputs (station B). Station files are downloaded on demand.
For the four grids of the first study this rule picks the same stations as the fixed table in build_summer2.
"""
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

EXT = Path(__file__).resolve().parent.parent
METEO = EXT / "data-meteo"
BASE = "https://data.geo.admin.ch/ch.meteoschweiz.ogd-smn"
NEED = ["gre000z0", "tre200s0", "fkl010z0"]


def lv95_to_wgs84(E, N):
    """swisstopo approximate formulas (about 1 m accuracy)."""
    y, x = (E - 2600000) / 1e6, (N - 1200000) / 1e6
    lam = 2.6779094 + 4.728982 * y + 0.791484 * y * x + 0.1306 * y * x ** 2 - 0.0436 * y ** 3
    phi = 16.9023892 + 3.238272 * x - 0.270978 * y ** 2 - 0.002528 * x ** 2 - 0.0447 * y ** 2 * x - 0.0140 * x ** 3
    return phi * 100 / 36, lam * 100 / 36


def station_file(abbr):
    s = abbr.lower()
    p = METEO / f"smn_{s}_10min_2020-2029.csv"
    if not p.exists():
        METEO.mkdir(exist_ok=True)
        subprocess.run(["curl", "-sSL", "-f", "-o", str(p), f"{BASE}/{s}/ogd-smn_{s}_t_historical_2020-2029.csv"],
                       check=True)
    return p


@lru_cache(None)
def complete(abbr):
    try:
        p = station_file(abbr)
    except subprocess.CalledProcessError:
        return False
    head = pd.read_csv(p, sep=";", nrows=0).columns
    if not set(NEED) <= set(head):
        return False
    df = pd.read_csv(p, sep=";", usecols=["reference_timestamp"] + NEED)
    t = pd.to_datetime(df.reference_timestamp, format="%d.%m.%Y %H:%M")
    df = df[(t >= "2023-01-01") & (t < "2024-08-06")]
    return len(df) > 0.95 * 82_000 and bool((df[NEED].notna().mean() >= 0.95).all())


def stations_for(g, max_candidates=8):
    """-> (truth station, forecast station, lat, lon) for grid id g (e.g. LV__Jura-Rural__6810-4_0_2_grid)."""
    b = pd.read_csv(EXT / "data" / "grid_topology" / Path(*g.split("__")) / "bus_geodata.csv")
    E, N = b.x.mean(), b.y.mean()
    st = pd.read_csv(METEO / "meta_stations.csv", sep=";", encoding="latin1")
    d = np.hypot(st.station_coordinates_lv95_east - E, st.station_coordinates_lv95_north - N)
    ok = [s for s in st.station_abbr[np.argsort(d.to_numpy())][:max_candidates] if complete(s)][:2]
    if len(ok) < 2:
        raise RuntimeError(f"{g}: fewer than two complete stations among the {max_candidates} nearest")
    lat, lon = lv95_to_wgs84(E, N)
    return ok[0].lower(), ok[1].lower(), lat, lon
