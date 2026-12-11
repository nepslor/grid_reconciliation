"""Vectorised AC power flow for radial feeders (fixed-point / Z-bus iteration).

V = V0 + Zt @ I_inj, with Zt = A diag(z) A^T (A: bus x branch path incidence from the root),
I_inj = conj(S_inj / V) - y_sh * V. Solves many load scenarios at once.
"""
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd


class RadialFeeder:
    def __init__(self, topo_dir: Path, sn_mva: float = 1.0, f_hz: float = 50.0):
        buses = pd.read_csv(topo_dir / "buses.csv").set_index("bus")
        lines = pd.read_csv(topo_dir / "lines.csv")
        trafos = pd.read_csv(topo_dir / "trafos.csv")
        ext = pd.read_csv(topo_dir / "ext_grid.csv")
        loads = pd.read_csv(topo_dir / "loads.csv")
        if len(trafos) > 1:
            raise ValueError("more than one transformer")
        root = int(trafos.lv_bus.iloc[0]) if len(trafos) else int(ext.bus.iloc[0])

        g = nx.Graph()
        g.add_edges_from(zip(lines.from_bus, lines.to_bus))
        if g.number_of_edges() != g.number_of_nodes() - 1 or not nx.is_tree(g):
            raise ValueError("not radial")
        self.bus_ids = list(nx.bfs_tree(g, root))  # dataset ids, root first
        idx = {b: i for i, b in enumerate(self.bus_ids)}
        n = len(self.bus_ids)
        parent = {c: p for p, c in nx.bfs_edges(g, root)}

        vn = buses.loc[self.bus_ids, "vn_kv"].to_numpy()
        zbase = vn ** 2 / sn_mva
        z_br = np.zeros(n, complex)  # branch indexed by its child bus
        y_sh = np.zeros(n, complex)
        for r in lines.itertuples():
            a, b = idx[r.from_bus], idx[r.to_bus]
            child = b if parent.get(r.to_bus) == r.from_bus else a
            z = (r.r_ohm_per_km + 1j * r.x_ohm_per_km) * r.length_km / r.parallel
            z_br[child] = z / zbase[child]
            y = 1j * 2 * np.pi * f_hz * r.c_nf_per_km * 1e-9 * r.length_km * r.parallel
            y_pu = y * zbase[child]
            y_sh[a] += y_pu / 2
            y_sh[b] += y_pu / 2

        # path incidence: A[i, c] = 1 if branch ending at c lies on path root -> i
        A = np.zeros((n, n))
        for b in self.bus_ids[1:]:
            i = idx[b]
            node = b
            while node != root:
                A[i, idx[node]] = 1.0
                node = parent[node]
        self.Zt = (A * z_br) @ A.T
        self.y_sh = y_sh
        self.n = n
        self.sn_mva = sn_mva
        self.load_ids = loads["load"].to_numpy()
        self.load_bus = np.array([idx[b] for b in loads.bus])
        # load -> bus aggregation matrix
        self.L = np.zeros((len(self.load_ids), n))
        self.L[np.arange(len(self.load_ids)), self.load_bus] = 1.0

    def solve(self, p_mw, q_mvar, v0, tol=1e-10, max_iter=100, strict=True):
        """p_mw, q_mvar: (S, n_load) consumption; v0: (S,) complex root voltage (pu).
        Returns complex bus voltages (S, n_bus) in BFS order (root first).
        Plain fixed-point (Z-bus) iteration; samples that do not converge are retried with damping.
        strict=True raises if any sample still fails; strict=False returns NaN rows for them
        (an injection with no power-flow solution near the operating point, i.e. infeasible)."""
        s_load = (np.asarray(p_mw) + 1j * np.asarray(q_mvar)) @ self.L / self.sn_mva  # (S, n)
        S = s_load.shape[0]
        v0 = np.broadcast_to(np.asarray(v0, complex), (S,))
        V, ok = self._iterate(s_load, v0, 1.0, tol, max_iter)
        if not ok.all():
            bad = ~ok
            for alpha, it in [(0.5, 300)]:
                Vb, okb = self._iterate(s_load[bad], v0[bad], alpha, tol, it)
                idx = np.where(bad)[0]
                V[idx[okb]] = Vb[okb]
                bad[idx[okb]] = False
                if not bad.any():
                    break
            if bad.any():
                if strict:
                    raise RuntimeError(f"no convergence for {bad.sum()} of {S} samples")
                V[bad] = np.nan
        return V

    def _iterate(self, s_load, v0, alpha, tol, max_iter):
        """Damped fixed point on the samples still active; a sample stops as soon as it converges
        or clearly diverges (non-finite, step > 1 pu, or |V| > 2 pu)."""
        V = np.repeat(v0[:, None], self.n, axis=1).copy()
        ok = np.zeros(len(V), bool)
        act = np.ones(len(V), bool)
        with np.errstate(all="ignore"):
            for _ in range(max_iter):
                a = np.where(act)[0]
                Va = V[a]
                I = np.conj(-s_load[a] / Va) - self.y_sh * Va
                V_new = v0[a, None] + I @ self.Zt.T
                V_new[:, 0] = v0[a]
                err = np.abs(V_new - Va).max(1)
                V[a] = Va + alpha * (V_new - Va)
                ok[a] = err < tol
                dead = ~np.isfinite(err) | (err > 1.0) | (np.abs(V[a]).max(1) > 2.0)
                act[a] = ~ok[a] & ~dead
                if not act.any():
                    break
        return V, ok
