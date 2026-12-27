"""Monte Carlo out-of-sample stress test.

Compares four portfolio policies on common simulated semi-Markov market
paths (common random numbers):

  1. Merton              : single-regime constant weight (mu_bar, sigma_bar)
  2. Markov-switching    : exponential holding times (k=1, memoryless)
  3. Non-robust semi-Markov (eta=0)
  4. Robust semi-Markov (eta>0)

The DGP is a semi-Markov market with DFR holding times (k<1, as calibrated
on the S&P 500).  Investors' models are deliberately misspecified (e.g.
they believe IFR k>1) to measure robustness regret.

RNG: splitmix64 per-path streams (numba-safe, deterministic, thread-safe),
Box-Muller for normals.  Threading layer = workqueue (see project memory:
TBB layer segfaults under numpy 2.x).
"""
import os

os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")

import numpy as np
from numba import njit, prange


@njit(inline="always")
def _splitmix64(x):
    x = np.uint64(x)
    x += np.uint64(0x9E3779B97F4A7C15)
    z = x
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    return z


@njit(inline="always")
def _rand01(state):
    s = _splitmix64(state)
    return (s >> np.uint64(11)) * np.float64(1.0 / (np.uint64(1) << np.uint64(53))), s


@njit(inline="always")
def _stdnormal(state):
    u1, s = _rand01(state)
    u2, s2 = _rand01(s)
    u1 = max(u1, 1e-300)
    r = np.sqrt(-2.0 * np.log(u1))
    th = 2.0 * np.pi * u2
    return r * np.cos(th), s2


@njit(parallel=True)
def _simulate_paths(seed, n_paths, n_steps, dt, r, mu, sigma, k, lam, p, kappa):
    """Simulate semi-Markov regime + log-price + wealth-consistent paths.

    Returns states (n_paths, n_steps+1) and logS (n_paths, n_steps+1).
    Each path has an independent splitmix64 stream: seed + path*1000003.
    """
    N = mu.shape[0]
    states = np.zeros((n_paths, n_steps + 1), dtype=np.int64)
    logS = np.zeros((n_paths, n_steps + 1))
    for n in prange(n_paths):
        st = np.uint64(seed + n * 1000003)
        s = 0
        age = 0.0
        u0, st = _rand01(st)
        holding = lam[0] * (-np.log(max(u0, 1e-300))) ** (1.0 / k[0])
        for t in range(n_steps):
            states[n, t] = s
            z, st = _stdnormal(st)
            logS[n, t + 1] = logS[n, t] + (mu[s] - 0.5 * sigma[s] ** 2) * dt \
                + sigma[s] * np.sqrt(dt) * z
            age += dt
            if age >= holding:
                j = s
                q, st = _rand01(st)
                cump = 0.0
                for jj in range(N):
                    if jj != s:
                        cump += p[s, jj]
                        if q <= cump:
                            j = jj
                            break
                logS[n, t + 1] -= kappa[s, j]
                s = j
                age = 0.0
                u0, st = _rand01(st)
                holding = lam[j] * (-np.log(max(u0, 1e-300))) ** (1.0 / k[j])
        states[n, n_steps] = s
    return states, logS


@njit(inline="always")
def _bilinear(pi_grid, t_grid, u_grid, t, u, s, n_t, n_u):
    if t <= t_grid[0]:
        it = 0
    elif t >= t_grid[-1]:
        it = n_t - 2
    else:
        it = 0
        while it < n_t - 2 and t_grid[it + 1] < t:
            it += 1
    ft = (t - t_grid[it]) / (t_grid[it + 1] - t_grid[it] + 1e-30)
    if ft < 0:
        ft = 0.0
    if ft > 1:
        ft = 1.0
    if u <= u_grid[0]:
        iu = 0
    elif u >= u_grid[-1]:
        iu = n_u - 2
    else:
        iu = 0
        while iu < n_u - 2 and u_grid[iu + 1] < u:
            iu += 1
    fu = (u - u_grid[iu]) / (u_grid[iu + 1] - u_grid[iu] + 1e-30)
    if fu < 0:
        fu = 0.0
    if fu > 1:
        fu = 1.0
    v00 = pi_grid[s, it, iu]
    v01 = pi_grid[s, it, iu + 1]
    v10 = pi_grid[s, it + 1, iu]
    v11 = pi_grid[s, it + 1, iu + 1]
    return (v00 * (1 - ft) + v10 * ft) * (1 - fu) + (v01 * (1 - ft) + v11 * ft) * fu


@njit(parallel=True)
def _run_policy(seed, n_paths, n_steps, dt, r, mu, sigma, k, lam, p, kappa,
                pi_grid, t_grid, u_grid, T, policy_kind):
    """policy_kind 0 = Merton constant (pi_grid is (1,1,1)); 1 = grid policy."""
    N = mu.shape[0]
    n_t = t_grid.shape[0]
    n_u = u_grid.shape[0]
    wealth = np.zeros((n_paths, n_steps + 1))
    for n in prange(n_paths):
        st = np.uint64(seed + n * 1000003)
        wealth[n, 0] = 1.0
        s = 0
        age = 0.0
        u0, st = _rand01(st)
        holding = lam[0] * (-np.log(max(u0, 1e-300))) ** (1.0 / k[0])
        for t in range(n_steps):
            t_rem = T - t * dt
            if policy_kind == 0:
                w = pi_grid[0, 0, 0]
            else:
                w = _bilinear(pi_grid, t_grid, u_grid, t_rem, age, s, n_t, n_u)
            if w < 0:
                w = 0.0
            if w > 1.0:
                w = 1.0
            z, st = _stdnormal(st)
            dlog = (mu[s] - 0.5 * sigma[s] ** 2) * dt + sigma[s] * np.sqrt(dt) * z
            age += dt
            jumped = 0.0
            if age >= holding:
                j = s
                q, st = _rand01(st)
                cump = 0.0
                for jj in range(N):
                    if jj != s:
                        cump += p[s, jj]
                        if q <= cump:
                            j = jj
                            break
                jumped = kappa[s, j]
                s = j
                age = 0.0
                u0, st = _rand01(st)
                holding = lam[j] * (-np.log(max(u0, 1e-300))) ** (1.0 / k[j])
            wealth[n, t + 1] = wealth[n, t] * (
                (1.0 - w) * np.exp(r * dt) + w * np.exp(dlog - jumped))
    return wealth


def _sharpe(log_wealth, dt):
    ret = np.diff(log_wealth, axis=1) / dt
    mu = ret.mean(axis=1)
    sd = ret.std(axis=1)
    return np.where(sd > 1e-12, mu / sd, 0.0)


def _max_drawdown(wealth):
    peak = np.maximum.accumulate(wealth, axis=1)
    dd = (peak - wealth) / peak
    return dd.max(axis=1)


def run_stress_test(dgp, pi_grid, t_grid, u_grid, n_paths=4000, n_steps=None,
                    T=10.0, dt=1.0 / 252, seed=20261227):
    """Run stress test; returns dict policy_name -> metrics."""
    if n_steps is None:
        n_steps = int(round(T / dt))
    r = dgp["r"]
    mu = np.asarray(dgp["mu"], dtype=float)
    sigma = np.asarray(dgp["sigma"], dtype=float)
    k = np.asarray(dgp["k"], dtype=float)
    lam = np.asarray(dgp["lam"], dtype=float)
    p = np.asarray(dgp["p"], dtype=float)
    kappa = np.asarray(dgp["kappa"], dtype=float)

    results = {}
    for name, grid in pi_grid.items():
        g = np.asarray(grid, dtype=float)
        is_merton = (g.ndim == 0) or (g.ndim == 1 and g.size == 1) \
            or (g.ndim == 3 and g.shape[1] == 1 and g.shape[2] == 1)
        if is_merton:
            gg = np.zeros((1, 1, 1))
            gg[0, 0, 0] = float(np.asarray(grid).ravel()[0])
            kind = 0
        else:
            if g.ndim == 2:
                g = g[None, :, :]
            gg = g
            kind = 1
        W = _run_policy(seed, n_paths, n_steps, dt, r, mu, sigma, k, lam, p,
                        kappa, gg, np.asarray(t_grid, dtype=float),
                        np.asarray(u_grid, dtype=float), T, kind)
        logW = np.log(np.maximum(W, 1e-12))
        sharpe = _sharpe(logW, dt)
        mdd = _max_drawdown(W)
        term = W[:, -1]
        results[name] = {
            "sharpe_mean": float(sharpe.mean()),
            "sharpe_std": float(sharpe.std()),
            "mdd_mean": float(mdd.mean()),
            "mdd_std": float(mdd.std()),
            "term_mean": float(term.mean()),
            "term_std": float(term.std()),
            "wealth": W,
        }
    return results
