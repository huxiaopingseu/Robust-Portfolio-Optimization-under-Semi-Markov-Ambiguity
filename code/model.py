"""Model primitives for the robust semi-Markov portfolio problem.

Mathematical setup (SIAM J. Financial Math paper):

  * Semi-Markov regime chain I_t in S = {1,...,N} with holding time U_t.
  * Each state i has a Weibull(k_i, lambda_i) holding-time distribution and,
    conditional on leaving, jumps to state j with probability p_ij (j != i).
    Cause-specific hazard:  h_ij^0(u) = p_ij * h_i(u),  h_i(u) = (k_i/l_i)(u/l_i)^{k_i-1}.
  * Risky asset: dS/S = mu_i dt + sigma_i dW - sum_j int k N_ij(dt,dk)
    (proportional jump loss K_ij in [0, k_max) at regime switch).
  * Log utility, multiplier (Hansen-Sargent) robustness with ambiguity
    aversion eta > 0 over both the holding-time hazard and the jump-size
    distribution (timing x severity joint distortion).

The value function separates as J = ln x + g_i(t,u); see solver.py.
"""
from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class SemiMarkovParams:
    """Parameters of the semi-Markov robust portfolio model."""
    N: int                      # number of regimes
    mu: np.ndarray              # (N,) drift per regime
    sigma: np.ndarray           # (N,) vol per regime
    r: float                    # risk-free rate
    eta: float                  # ambiguity aversion
    # Weibull holding-time shape/scale per regime
    k: np.ndarray               # (N,) shape (k>1 IFR, k<1 DFR, k=1 exponential)
    lam: np.ndarray             # (N,) scale (years)
    # transition probabilities p[i,j] (j != i), p[i,i]=0, rows sum to 1
    p: np.ndarray               # (N,N)
    # proportional jump-loss at i->j switch, kappa[i,j] in [0,1)
    kappa: np.ndarray           # (N,N)
    pi_max: float = 0.98        # leverage cap (must be < 1/max kappa)
    T: float = 10.0             # horizon (years)

    def __post_init__(self):
        self.mu = np.asarray(self.mu, dtype=float)
        self.sigma = np.asarray(self.sigma, dtype=float)
        self.k = np.asarray(self.k, dtype=float)
        self.lam = np.asarray(self.lam, dtype=float)
        self.p = np.asarray(self.p, dtype=float)
        self.kappa = np.asarray(self.kappa, dtype=float)
        assert self.mu.shape == (self.N,)
        assert self.sigma.shape == (self.N,)
        assert self.k.shape == (self.N,)
        assert self.lam.shape == (self.N,)
        assert self.p.shape == (self.N, self.N)
        assert self.kappa.shape == (self.N, self.N)
        assert self.eta >= 0.0
        kmax = self.kappa.max()
        assert self.pi_max < 1.0 / kmax if kmax > 0 else True

    def hazard(self, u: np.ndarray) -> np.ndarray:
        """Per-regime holding-time hazard h_i(u), shape (N,) or (N, n_u)."""
        u = np.atleast_1d(np.asarray(u, dtype=float))
        k = self.k.reshape(-1, 1)
        lam = self.lam.reshape(-1, 1)
        # guard u=0 for k<1 (singular); clip to tiny positive
        uu = np.clip(u, 1e-12, None)
        h = (k / lam) * (uu / lam) ** (k - 1.0)
        if h.ndim == 2 and h.shape[1] == 1:
            h = h[:, 0]
        return h

    def cause_specific_hazard(self, u: np.ndarray) -> np.ndarray:
        """h_ij^0(u) = p_ij * h_i(u), shape (N,N,n_u)."""
        u = np.atleast_1d(np.asarray(u, dtype=float))
        h = self.hazard(u)                     # (N, n_u)
        return self.p[:, :, None] * h[:, None, :]   # (N,N,n_u)


def jump_moments_det(kappa, eta, pi):
    """Jump moments under a DETERMINISTIC proportional loss kappa.

    Returns (m0, m1) where
      m0 = E[(1 - pi*K)^{-eta}]   = (1 - pi*kappa)^{-eta}
      m1 = E[K (1 - pi*K)^{-eta-1}] = kappa (1 - pi*kappa)^{-eta-1}
    """
    kappa = np.asarray(kappa, dtype=float)
    pi = np.asarray(pi, dtype=float)
    base = 1.0 - pi * kappa
    base = np.clip(base, 1e-12, None)
    m0 = base ** (-eta)
    m1 = kappa * base ** (-eta - 1.0)
    return m0, m1


def gauss_legendre(n):
    """Gauss-Legendre nodes and weights on [0,1]."""
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (x + 1.0), 0.5 * w


def jump_moments_beta(eta, pi, kmax, a, b, nq=64):
    """Jump moments under a Beta(a,b) loss scaled to [0, kmax].

    Severity ambiguity: the worst-case jump distribution is the Esscher
    tilt  phi*(k) propto (1-pi k)^{-eta} beta(k).  Here we only need the two
    moments that enter the optimality system.
    """
    z, wz = gauss_legendre(nq)
    k = kmax * z
    dens = (k ** (a - 1.0)) * ((kmax - k) ** (b - 1.0))
    dens /= dens.sum() * (kmax / nq) * 0 + 1.0  # normalize numerically
    dens = dens / (dens * (kmax / nq)).sum() if False else dens
    # proper Beta normalization on [0,kmax]:
    from scipy.special import beta as beta_fn
    Z = beta_fn(a, b) * (kmax ** (a + b - 1.0))
    dens = (k ** (a - 1.0)) * ((kmax - k) ** (b - 1.0)) / Z
    pi = np.asarray(pi, dtype=float)
    base = np.clip(1.0 - pi * k, 1e-12, None)
    m0 = np.sum(dens * base ** (-eta) * (kmax / nq))
    m1 = np.sum(dens * k * base ** (-eta - 1.0) * (kmax / nq))
    return m0, m1
