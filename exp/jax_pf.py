"""JAX version of the radial-feeder power flow and of the partial-observability constraint for JNLR.

Ambient vector of the exact projection (same rows as the linear WLS of run_pobs.R3a):
  z = [P_met (m), Q_met (m), U_P, U_Q, |V| at the voltage buses (k), angle there (k, if observed), P_unm (u), Q_unm (u)]
The first D entries are the forecast columns; the last 2u are the unmetered loads (prior rows).
Constraint f(z) = 0 (D - 2m rows): U and the voltage readings equal the power flow of the injections in z.
"""
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

N_PF = 15  # fixed-point iterations; converged to < 1e-10 on all four feeders at the heaviest observed loads


class JaxFeeder:
    def __init__(self, S):
        f = S["f"]
        self.L, self.m, self.k, self.vang = S["L"], len(S["met"]), len(S["vbus"]), S["vang"]
        self.u = len(S["unm"])
        self.D = 2 * self.m + 2 + (2 if self.vang else 1) * self.k
        self.met, self.unm, self.vbus = (jnp.asarray(S[a]) for a in ("met", "unm", "vbus"))
        self.Zt = jnp.asarray(f.Zt, dtype=jnp.complex128)
        self.ysh = jnp.asarray(f.y_sh)
        self.Lm = jnp.asarray(f.L) / f.sn_mva
        self.sn = f.sn_mva
        self.n = f.n

    def voltages(self, x):
        """x = [P (L), Q (L)] load consumption in MW / Mvar -> complex bus voltages (n,), root = 1 pu."""
        s = (x[:self.L] + 1j * x[self.L:]) @ self.Lm
        root = jnp.zeros(self.n).at[0].set(1.0)

        def it(_, V):
            I = jnp.conj(-s / V) - self.ysh * V
            return jnp.where(root > 0, 1.0 + 0j, 1.0 + self.Zt @ I)

        return jax.lax.fori_loop(0, N_PF, it, jnp.ones(self.n, jnp.complex128))

    def root_flow(self, x, V):
        s = (x[:self.L] + 1j * x[self.L:]) @ self.Lm
        I = jnp.conj(-s[1:] / V[1:]) - self.ysh[1:] * V[1:]
        S0 = (s[0] + V[0] * jnp.conj(-I.sum())) * self.sn
        return S0.real, S0.imag

    def observables(self, x, V=None):
        """Forecast columns [P_met, Q_met, U_P, U_Q, |V| (, angle) at the voltage buses] implied by injections x."""
        V = self.voltages(x) if V is None else V
        P0, Q0 = self.root_flow(x, V)
        L, met = self.L, self.met
        return jnp.concatenate([x[met], x[L + met], jnp.stack([P0 - x[met].sum(), Q0 - x[L + met].sum()]),
                                jnp.abs(V[self.vbus])] + ([jnp.angle(V[self.vbus])] if self.vang else []))

    def x_of_z(self, z):
        m, D, u, L = self.m, self.D, self.u, self.L
        x = jnp.zeros(2 * L)
        x = x.at[self.met].set(z[:m]).at[L + self.met].set(z[m:2 * m])
        return x.at[self.unm].set(z[D:D + u]).at[L + self.unm].set(z[D + u:])

    def constraint(self, z):
        x = self.x_of_z(z)
        return z[2 * self.m:self.D] - self.observables(x)[2 * self.m:]

    def z_of_x(self, x):
        """Inverse of x_of_z completed with the implied observables (a point on the manifold)."""
        return jnp.concatenate([self.observables(x), x[self.unm], x[self.L + self.unm]])
