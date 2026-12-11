"""Convert the ETH/EKZ smart-meter CSVs into one array: net P and net Q in kW / kvar, 15 min, 2023-2024 (UTC).
Output: data-ekz/ekz_net.npz with P, Q (T, M) float32, meter_ids, timestamps."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd

SRC = Path(sys.argv[1])
IDX = pd.date_range("2022-12-31 23:00", "2024-12-31 22:45", freq="15min", tz="UTC")


def one(p):
    df = pd.read_csv(p, sep=";", parse_dates=["timestamp_utc"]).set_index("timestamp_utc").reindex(IDX)
    P = 4 * (df.kWh_to_installation - df.kWh_to_grid)
    Q = 4 * (df.kvarh_to_installation - df.kvarh_to_grid)
    return int(p.stem), P.to_numpy(np.float32), Q.to_numpy(np.float32)


if __name__ == "__main__":
    files = sorted((SRC / "smart_meter_data").glob("*.csv"))
    with ProcessPoolExecutor(8) as ex:
        res = list(ex.map(one, files, chunksize=20))
    ids = np.array([r[0] for r in res])
    P = np.stack([r[1] for r in res], 1)
    Q = np.stack([r[2] for r in res], 1)
    np.savez(SRC / "ekz_net.npz", P=P, Q=Q, meter_ids=ids, timestamps=IDX.astype("int64"))
    print(P.shape, "missing frac", np.isnan(P).mean())
