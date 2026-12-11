import sys, time, numpy as np, pandas as pd
from pathlib import Path
from pf import RadialFeeder
D = Path(__file__).resolve().parent.parent / "data"
for g in sys.argv[1:]:
    f = RadialFeeder(D / "grid_topology" / Path(*g.split("__")))
    lp = pd.read_csv(D / "load_power" / Path(*g.split("__")).with_suffix(".csv"))
    P = lp[[f"load_{i}_p_mw" for i in f.load_ids]].to_numpy(); Q = lp[[f"load_{i}_q_mvar" for i in f.load_ids]].to_numpy()
    b = pd.read_parquet(D / "power_flow_results" / g / "bus.parquet")
    vm = b.pivot(index="timestamp_utc", columns="bus", values="vm_pu")[f.bus_ids].to_numpy()
    va = b.pivot(index="timestamp_utc", columns="bus", values="va_degree")[f.bus_ids].to_numpy()
    v0 = vm[:, 0] * np.exp(1j * np.deg2rad(va[:, 0]))
    t = time.time(); V = f.solve(P, Q, v0); dt = time.time() - t
    dang = np.angle(V / V[:, :1], deg=True) - (va - va[:, :1])
    print(f"{g}: n_bus={f.n} n_load={len(f.load_ids)} T={len(P)} solve {dt:.2f}s | max|dVm|={np.abs(np.abs(V)-vm).max():.2e} "
          f"max|dVa|={np.abs(dang).max():.2e} deg | min Vm={vm.min():.4f} | root V std={vm[:,0].std():.1e}")
