"""Weighted projection onto {z : f(z) = 0}: the algorithm of jnlr.reconcile.make_solver (Gauss-Newton on the
KKT system with Armijo backtracking on ||f||, started at zhat), with a choice of Jacobian mode.

jnlr's make_solver always uses jax.jacfwd, which costs one pass through f per input coordinate. Here the
constraints are far fewer than the coordinates (e.g. 22 vs 104 on Jura-Urban), so reverse mode (one pass per
constraint) is about 4x cheaper per iteration and gives the same iterates.
"""
import jax
import jax.numpy as jnp
from jax import lax


def make_solver(f, n_input, w=None, n_iterations=2, damping=1e-5, beta=0.5, c_armijo=1e-4, max_bt=12,
                jac="rev"):
    W = jnp.eye(n_input) if w is None else jnp.asarray(w)
    jac_f = jax.jacrev(f) if jac == "rev" else jax.jacfwd(f)
    H = W + damping * jnp.eye(n_input)

    def step(z, lam, zhat):
        J = jnp.atleast_2d(jac_f(z))
        g = W @ (z - zhat) + J.T @ lam
        c = jnp.atleast_1d(f(z))
        Hinv_g = jnp.linalg.solve(H, g)
        Hinv_Jt = jnp.linalg.solve(H, J.T)
        S = J @ Hinv_Jt + damping * jnp.eye(J.shape[0])
        dlam = jnp.linalg.solve(S, c - J @ Hinv_g)
        return -(Hinv_g + Hinv_Jt @ dlam), dlam, c

    def backtrack(z, dz, c0):
        f0 = jnp.linalg.norm(c0)
        fn = lambda a: jnp.linalg.norm(jnp.atleast_1d(f(z + a * dz)))

        def cond(s):
            k, a = s
            return (k < max_bt) & (fn(a) > (1.0 - c_armijo * a) * f0)

        return lax.while_loop(cond, lambda s: (s[0] + 1, beta * s[1]), (0, 1.0))[1]

    def solve_single(zhat):
        m = jnp.atleast_1d(f(zhat)).shape[0]

        def body(_, s):
            z, lam = s
            dz, dlam, c = step(z, lam, zhat)
            a = backtrack(z, dz, c)
            return z + a * dz, lam + a * dlam

        return lax.fori_loop(0, n_iterations, body, (zhat, jnp.zeros(m)))[0]

    return jax.jit(jax.vmap(solve_single))
