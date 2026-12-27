"""HJB-Isaacs solver for the robust semi-Markov portfolio problem.

Solves the reduced system (log utility, additive separation J = ln x + g_i(t,u)):

    d_t g_i + d_u g_i + H_i(t,u) = 0,   g_i(T,u) = 0,

    H_i(t,u) = sup_{pi in [0,pi_max]} { r + pi(mu_i - r) - (1/2) pi^2 sigma_i^2
                + (1/eta) sum_{j != i} h_ij^0(u) [ 1 - e^{-eta Dg_ij} M0_ij(pi) ] }

with Dg_ij = g_j(t,0) - g_i(t,u), M0_ij(pi) = E[(1 - pi K_ij)^{-eta}].

Backward time tau = T - t, method of characteristics (du/dtau = -1).  The
self-state reaction term is treated semi-implicitly (IMEX) for the stiff IFR
tail.  The eta -> 0 limit (plain non-robust semi-Markov) is handled exactly.

The inner Newton for pi* is compiled with numba (workqueue threading layer,
see project memory: TBB segfaults under numpy 2.x).
"""
import os

os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")

import numpy as np
from numba import njit, prange

from model import SemiMarkovParams


@njit
def _solve_kernel(N, n_u, n_steps, h, T, u, mu, sigma, r, eta, k, lam, p,
                  kappa, pi_max, store_every):
    """Compiled solver.  Returns (pi_store, theta_store, g_bound_store,
    g0, t_store, store_times)."""
    # precompute per-state hazard H[i, m]
    Hh = np.zeros((N, n_u))
    for i in range(N):
        ki = k[i]
        li = lam[i]
        for m in range(n_u):
            um = u[m]
            if um < 1e-12:
                um = 1e-12
            Hh[i, m] = (ki / li) * (um / li) ** (ki - 1.0)

    g = np.zeros((N, n_u))
    n_t = n_steps // store_every + 2      # stored steps + final present slice
    pi_store = np.zeros((n_t, N, n_u))
    theta_store = np.zeros((n_t, N, N, n_u))
    g_bound_store = np.zeros((n_t, N))
    t_store = np.zeros(n_t)
    store_times = np.zeros(n_t, dtype=np.int64)
    stored = 0

    pi_prev = np.full((N, n_u), 0.5 * pi_max)

    for step in range(n_steps):
        b = g[:, 0].copy()
        g_new = np.zeros((N, n_u))
        for i in range(N):
            mui = mu[i]
            sigi = sigma[i]
            # ---- Newton for pi ----
            pi = pi_prev[i].copy()
            for _ in range(12):
                R = np.full(n_u, mui - r) - pi * sigi * sigi
                dR = np.full(n_u, -sigi * sigi)
                for j in range(N):
                    if j == i:
                        continue
                    h_ij = p[i, j] * Hh[i]
                    Dg = b[j] - g[i]
                    e = np.exp(-eta * Dg)
                    kap = kappa[i, j]
                    base = 1.0 - pi * kap
                    for m in range(n_u):
                        if base[m] < 1e-12:
                            base[m] = 1e-12
                    m1 = kap * base ** (-eta - 1.0)
                    R = R - h_ij * e * m1
                    dm1 = kap * kap * (eta + 1.0) * base ** (-eta - 2.0)
                    dR = dR - h_ij * e * dm1
                step_p = R / dR
                for m in range(n_u):
                    pi[m] -= step_p[m]
                    if pi[m] < 0.0:
                        pi[m] = 0.0
                    elif pi[m] > pi_max:
                        pi[m] = pi_max
            # ---- Hamiltonian + reaction coeff ----
            A = np.zeros(n_u)
            jump = np.zeros(n_u)
            for j in range(N):
                if j == i:
                    continue
                h_ij = p[i, j] * Hh[i]
                Dg = b[j] - g[i]
                e = np.exp(-eta * Dg)
                kap = kappa[i, j]
                base = 1.0 - pi * kap
                for m in range(n_u):
                    if base[m] < 1e-12:
                        base[m] = 1e-12
                m0 = base ** (-eta)
                A += h_ij * e * m0
                if eta <= 1e-8:
                    jump += h_ij * (Dg + np.log(base))
                else:
                    jump += h_ij * (1.0 - e * m0) / eta
            drift = r + pi * (mui - r) - 0.5 * pi * pi * sigi * sigi
            H = drift + jump
            # ---- IMEX transport ----
            g_prev = np.empty(n_u)
            for m in range(n_u - 1):
                g_prev[m] = g[i, m + 1]
            g_prev[n_u - 1] = g[i, n_u - 1]
            Hsh = np.empty(n_u); Ash = np.empty(n_u)
            for m in range(n_u - 1):
                Hsh[m] = H[m + 1]; Ash[m] = A[m + 1]
            Hsh[n_u - 1] = H[n_u - 1]; Ash[n_u - 1] = A[n_u - 1]
            for m in range(n_u):
                g_new[i, m] = (g_prev[m] + h * (Hsh[m] + Ash[m] * g_prev[m])) \
                    / (1.0 + h * Ash[m])
            g_new[i, n_u - 1] = g_new[i, n_u - 2]
            pi_prev[i] = pi
        g = g_new

        if step % store_every == 0:
            t_store[stored] = T - step * h
            store_times[stored] = step
            for i in range(N):
                pi_store[stored, i] = pi_prev[i]
                g_bound_store[stored, i] = g[i, 0]
                for j in range(N):
                    if j != i:
                        Dg = g[j, 0] - g[i]
                        theta_store[stored, i, j] = np.exp(-eta * Dg)
            stored += 1

    # final present-time slice (t=0)
    t_store[stored] = 0.0
    store_times[stored] = n_steps
    for i in range(N):
        pi_store[stored, i] = pi_prev[i]
        g_bound_store[stored, i] = g[i, 0]
        for j in range(N):
            if j != i:
                Dg = g[j, 0] - g[i]
                theta_store[stored, i, j] = np.exp(-eta * Dg)
    stored += 1

    return pi_store[:stored], theta_store[:stored], g_bound_store[:stored], \
        g, t_store[:stored], store_times[:stored]


def solve(P, h=0.005, u_max=None, store_every=10):
    """Solve the robust semi-Markov HJB system.

    Returns dict with keys t_grid, u_grid, pi, theta, g0, g_bound, h, u_max.
    """
    T = P.T
    if u_max is None:
        u_max = T + 6.0
    n_u = int(round(u_max / h)) + 1
    u = np.arange(n_u) * h
    n_steps = int(round(T / h))
    N = P.N

    pi_s, th_s, gb_s, g0, t_s, s_t = _solve_kernel(
        N, n_u, n_steps, h, T, u,
        P.mu.astype(np.float64), P.sigma.astype(np.float64),
        np.float64(P.r), np.float64(P.eta),
        P.k.astype(np.float64), P.lam.astype(np.float64),
        P.p.astype(np.float64), P.kappa.astype(np.float64),
        np.float64(P.pi_max), np.int64(store_every))

    return {
        "t_grid": t_s, "u_grid": u, "pi": pi_s,
        "theta": th_s, "g0": g0, "g_bound": gb_s,
        "h": h, "u_max": u_max, "n_steps": n_steps,
        "store_times": s_t,
    }
