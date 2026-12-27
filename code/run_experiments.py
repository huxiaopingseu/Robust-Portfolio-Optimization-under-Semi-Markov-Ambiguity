"""Main experiment runner: solves the robust semi-Markov HJB system across
the theory-illustration cases and the S&P-500-calibrated case, then runs the
out-of-sample stress test.  Writes all numeric results to results/*.npz and
a summary JSON consumed by make_figures.py.
"""
import json
import sys
import time

import numpy as np

sys.path.insert(0, "code")
from model import SemiMarkovParams
from solver import solve
from stress_test import run_stress_test

FIG = "figures"
RES = "results"


def two_state_params(kappa12=0.05, eta=2.0, k1=2.0, T=10.0):
    """Two-state (bull=0 / bear=1) benchmark.  Bull -> bear with crash."""
    return SemiMarkovParams(
        N=2,
        mu=np.array([0.09, 0.03]),
        sigma=np.array([0.16, 0.32]),
        r=0.02,
        eta=eta,
        k=np.array([k1, 1.2]),
        lam=np.array([2.0, 0.8]),
        p=np.array([[0.0, 1.0], [1.0, 0.0]]),
        kappa=np.array([[0.0, kappa12], [0.0, 0.0]]),
        T=T)


def main():
    t0 = time.time()
    np.savez(f"{RES}/meta.npz")  # placeholder (overwritten below)

    # ============================================================
    # Experiment 1: IFR vs DFR strategy surface (two-state, eta=2)
    # ============================================================
    print("Exp1: IFR vs DFR (two-state, eta=2)...")
    res_ifr = solve(two_state_params(k1=2.0), h=0.01, store_every=100)
    res_dfr = solve(two_state_params(k1=0.6), h=0.01, store_every=100)
    np.savez(f"{RES}/exp1_ifr_dfr.npz",
             u=res_ifr["u_grid"], t=res_ifr["t_grid"],
             pi_ifr=res_ifr["pi"], theta_ifr=res_ifr["theta"],
             pi_dfr=res_dfr["pi"], theta_dfr=res_dfr["theta"])

    # ============================================================
    # Experiment 2: eta sweep (comparative statics of de-risking)
    # ============================================================
    print("Exp2: eta sweep (two-state IFR k=2)...")
    etas = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0]
    pi_sweep = []
    theta_sweep = []
    for eta in etas:
        r = solve(two_state_params(eta=eta, k1=2.0), h=0.01, store_every=10000)
        pi_sweep.append(r["pi"][-1])          # present-time slice (N, n_u)
        theta_sweep.append(r["theta"][-1])
    np.savez(f"{RES}/exp2_eta_sweep.npz", etas=np.array(etas),
             u=res_ifr["u_grid"], pi=np.array(pi_sweep),
             theta=np.array(theta_sweep))

    # ============================================================
    # Experiment 3: three-state (bull / sideways / bear) path distortion
    # ============================================================
    print("Exp3: three-state competing risks...")
    P3 = SemiMarkovParams(
        N=3,
        mu=np.array([0.09, 0.05, -0.02]),
        sigma=np.array([0.16, 0.20, 0.35]),
        r=0.02, eta=2.0,
        k=np.array([2.0, 1.5, 1.2]),
        lam=np.array([2.0, 1.0, 0.7]),
        p=np.array([[0.0, 0.6, 0.4], [0.5, 0.0, 0.5], [0.1, 0.9, 0.0]]),
        kappa=np.array([[0.0, 0.02, 0.15], [0.0, 0.0, 0.10], [0.0, 0.0, 0.0]]),
        T=10.0)
    res3 = solve(P3, h=0.01, store_every=100)
    np.savez(f"{RES}/exp3_three_state.npz", u=res3["u_grid"], t=res3["t_grid"],
             pi=res3["pi"], theta=res3["theta"], g_bound=res3["g_bound"])

    # ============================================================
    # Experiment 4: calibrated S&P 500 model (monthly bull/bear cycle)
    # ============================================================
    print("Exp4: calibrated S&P 500 model...")
    with open(f"{RES}/calibration_monthly.json") as f:
        cal = json.load(f)
    k_cal = np.array(cal["k"]); lam_cal = np.array(cal["lam"])
    mu_cal = np.array(cal["mu"]); sig_cal = np.array(cal["sigma"])
    p_cal = np.array(cal["p"]); kappa_cal = np.array(cal["kappa"])
    r_cal = cal["r"]
    P_cal = SemiMarkovParams(
        N=3, mu=mu_cal, sigma=sig_cal, r=r_cal, eta=2.0,
        k=k_cal, lam=lam_cal, p=p_cal, kappa=kappa_cal, T=5.0)
    res_cal = solve(P_cal, h=0.01, store_every=100, u_max=8.0)
    np.savez(f"{RES}/exp4_calibrated.npz", u=res_cal["u_grid"],
             t=res_cal["t_grid"], pi=res_cal["pi"], theta=res_cal["theta"],
             params=dict(k=k_cal.tolist(), lam=lam_cal.tolist(),
                         mu=mu_cal.tolist(), sigma=sig_cal.tolist(),
                         p=p_cal.tolist(), kappa=kappa_cal.tolist(), r=r_cal))

    # ============================================================
    # Experiment 5: out-of-sample stress test (misspecification regret)
    # ============================================================
    print("Exp5: stress test...")
    # TRUE DGP: 3-state monthly bull/bear calibrated model
    dgp = dict(r=r_cal, mu=mu_cal, sigma=sig_cal, k=k_cal, lam=lam_cal,
               p=p_cal, kappa=kappa_cal)
    T = 5.0
    # strategy surfaces: reuse calibrated robust solve grid
    t_grid = res_cal["t_grid"]
    u_grid = res_cal["u_grid"]
    # robust strategy (eta=2)
    pi_robust = res_cal["pi"]
    # non-robust (eta=0)
    P_cal0 = SemiMarkovParams(
        N=3, mu=mu_cal, sigma=sig_cal, r=r_cal, eta=0.0,
        k=k_cal, lam=lam_cal, p=p_cal, kappa=kappa_cal, T=5.0)
    res_cal0 = solve(P_cal0, h=0.01, store_every=100, u_max=8.0)
    pi_nonrobust = res_cal0["pi"]
    # Markov-switching (k=1, memoryless)
    P_mark = SemiMarkovParams(
        N=3, mu=mu_cal, sigma=sig_cal, r=r_cal, eta=0.0,
        k=np.ones(3), lam=lam_cal, p=p_cal, kappa=kappa_cal, T=5.0)
    res_mark = solve(P_mark, h=0.01, store_every=100, u_max=8.0)
    pi_markov = res_mark["pi"]
    # Merton (unconditional mean/vol)
    mu_bar = float((mu_cal * np.array(cal["regime_frac"])).sum())
    sig_bar = float((sig_cal * np.array(cal["regime_frac"])).sum())
    pi_merton = (mu_bar - r_cal) / sig_bar ** 2
    pi_merton = max(0.0, min(0.98, pi_merton))

    print(f"  Merton weight = {pi_merton:.3f}")
    res_stress = run_stress_test(
        dgp,
        {"Merton": pi_merton,
         "Markov": pi_markov,
         "SemiMarkov(eta=0)": pi_nonrobust,
         "Robust(eta=2)": pi_robust},
        t_grid, u_grid, n_paths=6000, T=T, dt=1.0 / 252)
    stress_summary = {}
    for name, m in res_stress.items():
        stress_summary[name] = {kk: m[kk] for kk in m if kk != "wealth"}
    with open(f"{RES}/stress_summary.json", "w") as f:
        json.dump(stress_summary, f, indent=2)
    # save wealth percentiles for figure
    for name, m in res_stress.items():
        np.save(f"{RES}/wealth_{name.replace('=', '').replace('(', '').replace(')', '')}.npy",
                m["wealth"])
    print(json.dumps(stress_summary, indent=2))

    print(f"\nAll experiments done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
