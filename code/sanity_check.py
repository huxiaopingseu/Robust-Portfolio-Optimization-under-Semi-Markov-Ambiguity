"""Analytic sanity checks for the solver.

Case A (no jump, no transitions -> independent Merton):
  p = 0 matrix, kappa = 0.  Then H_i = r + pi(mu_i-r) - 1/2 pi^2 sigma_i^2
  (jump term vanishes), so pi* = (mu_i-r)/sigma_i^2 (Merton) and
  g_i(t,u) = (r + (mu_i-r)^2/(2 sigma_i^2)) (T - t), independent of u.

Case B (eta -> 0, no jump): multiplier preferences degenerate to the plain
  semi-Markov problem; pi* still equals Merton (jump term independent of pi).

Case C (eta -> 0, kappa>0): ordinary (non-robust) semi-Markov with crash.
"""
import numpy as np
import sys

sys.path.insert(0, "code")
from model import SemiMarkovParams
from solver import solve

r = 0.02
mu = np.array([0.08, 0.04])
sigma = np.array([0.20, 0.30])
N = 2


def merton(mui, si):
    return (mui - r) / si ** 2, r + (mui - r) ** 2 / (2 * si ** 2)


print("=== Case A: independent Merton (p=0, kappa=0) ===")
P = SemiMarkovParams(
    N=N, mu=mu, sigma=sigma, r=r, eta=1.0,
    k=np.array([1.0, 1.0]), lam=np.array([1.0, 1.0]),
    p=np.zeros((N, N)), kappa=np.zeros((N, N)), T=5.0)
res = solve(P, h=0.01, store_every=10000)
# final slice pi at t=0 (index -1), state 0
pi_hat = res["pi"][-1, 0]
g0 = res["g0"][0]
pi_m, g_m = merton(mu[0], sigma[0])
print(f"state0 pi* numeric {pi_hat[0]:.6f} vs Merton {pi_m:.6f}")
print(f"state0 g0  numeric {g0[0]:.6f} vs Merton {g_m*P.T:.6f}")
print(f"pi independent of u?  max-min = {pi_hat.max()-pi_hat.min():.2e}")

print("\n=== Case B: eta->0, no jump (should equal Merton pi) ===")
P = SemiMarkovParams(
    N=N, mu=mu, sigma=sigma, r=r, eta=1e-4,
    k=np.array([2.0, 2.0]), lam=np.array([1.5, 1.0]),
    p=np.array([[0.0, 1.0], [1.0, 0.0]]), kappa=np.zeros((N, N)), T=5.0)
res = solve(P, h=0.01, store_every=10000)
pi0 = res["pi"][-1, 0][0]
print(f"state0 pi* = {pi0:.6f} vs Merton {pi_m:.6f}")

print("\n=== Case C: eta->0, kappa>0 (non-robust semi-Markov w/ crash) ===")
kappa = np.array([[0.0, 0.35], [0.0, 0.0]])
P = SemiMarkovParams(
    N=N, mu=mu, sigma=sigma, r=r, eta=1e-4,
    k=np.array([2.0, 2.0]), lam=np.array([1.5, 1.0]),
    p=np.array([[0.0, 1.0], [1.0, 0.0]]), kappa=kappa, T=5.0)
res = solve(P, h=0.01, store_every=10000)
pi1 = res["pi"][-1, 0]
print(f"state0 pi*(u): u=0 {pi1[0]:.4f}, u=1y {pi1[100]:.4f}, u=3y {pi1[300]:.4f}")
print("expect: lower than Merton (crash risk), decreasing in u (IFR) ->")
print(f"  Merton reference = {pi_m:.4f}")
