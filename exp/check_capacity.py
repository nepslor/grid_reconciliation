"""Can a grid carry realistic residential load? Power flow with real EKZ households, several per building, calibrated
to the design peak (assign_loads.buildings):
  winter/peak case: the whole of 2023, loads only;
  summer case:      2024-05-27 .. 07-28 with PV on 50% of buildings, sized for 42% self-consumption (build_summer2).
Reports per grid: transformer loading (|S| at the root / rating), worst cable loading (|I| / (max_i x parallel)),
min and max |V|, and the share of time steps with any cable above 100%, any |V| < 0.95 or > 1.05 pu.
The root is held at 1.0 pu (transformer impedance not modelled, as in the experiments).

usage: python check_capacity.py GRID [GRID ...] [--out capacity.csv]
"""
import argparse
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

import assign_loads as al
from pf import RadialFeeder

EXT = Path(__file__).resolve().parent.parent


def branch_data(f, topo):
    """Branch (indexed by child bus) rating in pu current and the path-incidence matrix A."""
    lines = pd.read_csv(topo / "lines.csv")
    root = f.bus_ids[0]
    g = nx.Graph()
    g.add_edges_from(zip(lines.from_bus, lines.to_bus))
    parent = {c: p for p, c in nx.bfs_edges(g, root)}
    idx = {b: i for i, b in enumerate(f.bus_ids)}
    i_base_ka = f.sn_mva / (np.sqrt(3) * 0.4)
    rate = np.full(f.n, np.inf)
    for r in lines.itertuples():
        child = r.to_bus if parent.get(r.to_bus) == r.from_bus else r.from_bus
        rate[idx[child]] = r.max_i_ka * r.parallel / i_base_ka
    A = np.zeros((f.n, f.n))
    for b in f.bus_ids[1:]:
        node = b
        while node != root:
            A[idx[b], idx[node]] = 1.0
            node = parent[node]
    return rate, A


def run(f, rate, A, P, Q, chunk=4000):
    """P, Q (T, n_load) kW -> dict of extremes over T."""
    out = dict(s_root=0.0, i_max=0.0, v_min=9.0, v_max=0.0, t_over=0, t_vlo=0, t_vhi=0, T=len(P), fail=0)
    for s in range(0, len(P), chunk):
        V = f.solve(P[s:s + chunk] / 1e3, Q[s:s + chunk] / 1e3, 1.0 + 0j, strict=False)
        ok = ~np.isnan(V).any(1)
        out["fail"] += int((~ok).sum())
        V = V[ok]
        sl = ((P[s:s + chunk] + 1j * Q[s:s + chunk]) / 1e3)[ok] @ f.L / f.sn_mva
        I = np.conj(-sl / V) - f.y_sh * V                   # bus injections (pu)
        Ib = np.abs(I @ A)                                    # branch currents = sum over the subtree
        load = Ib[:, 1:] / rate[1:]
        vm = np.abs(V[:, 1:])
        s_root = np.abs(V[:, 0] * np.conj(-I.sum(1))) * f.sn_mva   # MVA drawn through the transformer
        out["s_root"] = max(out["s_root"], float(s_root.max()) if len(V) else 0)
        out["i_max"] = max(out["i_max"], float(load.max()) if len(V) else 0)
        out["v_min"] = min(out["v_min"], float(vm.min()) if len(V) else 9)
        out["v_max"] = max(out["v_max"], float(vm.max()) if len(V) else 0)
        out["t_over"] += int((load.max(1) > 1).sum())
        out["t_vlo"] += int((vm.min(1) < 0.95).sum())
        out["t_vhi"] += int((vm.max(1) > 1.05).sum())
    return out


def check(g, seed=0):
    import build_summer2 as b2
    topo = EXT / "data" / "grid_topology" / Path(*g.split("__"))
    f = RadialFeeder(topo)
    rate, A = branch_data(f, topo)
    sn = pd.read_csv(topo / "trafos.csv").sn_mva.iloc[0]
    meters, nh, D = al.buildings(g, seed)
    agg = lambda X: al.aggregate(X, meters.bld.to_numpy(), len(nh))
    res = {"grid": g, "n_load": len(nh), "n_hh": len(meters), "sfh": int(meters.sfh.sum()), "hp": int(meters.hp.sum()),
           "design_kW": D, "trafo_kVA": sn * 1e3}
    # winter / peak: 2023, loads only (P gaps filled as in the peak curve, Q gaps -> 0)
    P = agg(al.series23(meters))
    Q = agg(np.nan_to_num(al.series(meters, *al.Y23)[1]))
    w = run(f, rate, A, P, Q)
    res.update({f"y23_{k}": v for k, v in w.items()})
    res["y23_peak_kW"] = float(P.sum(1).max())
    # summer with PV: exactly the experiment's data (build_summer2)
    d, info, _ = b2.build(g, 0.5, 0.42, "scr", seed, "ekz")
    s = run(f, rate, A, d["P"] * 1e3, d["Q"] * 1e3)
    res.update({f"sum_{k}": v for k, v in s.items()})
    res["pv_kWp"] = float(info.kwp.sum())
    res["sum_min_net_kW"] = float(d["P"].sum(1).min() * 1e3)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("grids", nargs="+")
    ap.add_argument("--out", default="capacity.csv")
    a = ap.parse_args()
    grids = [x for g in a.grids for x in (Path(g).read_text().split() if g.endswith(".txt") else [g])]
    rows = []
    for g in grids:
        try:
            r = check(g)
        except ValueError as e:
            print(f"skipped: {e}", flush=True)
            continue
        rows.append(r)
        print(f"{g:42s} {r['n_hh']:3d} hh, trafo {r['trafo_kVA']:4.0f} kVA | 2023: peak {r['y23_peak_kW']:5.0f} kW (design {r['design_kW']:4.0f}), S/Sn {r['y23_s_root'] * 1e3 / r['trafo_kVA']:4.2f}, "
              f"cable {r['y23_i_max']:4.2f}, V [{r['y23_v_min']:.3f}, {r['y23_v_max']:.3f}] | summer+PV: S/Sn {r['sum_s_root'] * 1e3 / r['trafo_kVA']:4.2f}, "
              f"cable {r['sum_i_max']:4.2f}, V [{r['sum_v_min']:.3f}, {r['sum_v_max']:.3f}]", flush=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
