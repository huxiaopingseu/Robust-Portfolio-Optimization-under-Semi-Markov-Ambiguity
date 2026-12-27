"""Calibrate a 3-state (bull / sideways / bear) semi-Markov model to the
S&P 500 daily index.

Method (fully transparent and reproducible):

  1. Regime classification: trailing 250-trading-day (1y) log return,
       bull   :  r_1y >  +10%
       bear   :  r_1y <  -10%
       sideways: otherwise
     This yields persistent, semi-Markov-like runs of consecutive days.
  2. Holding times: for each regime, extract the run lengths (in years) and
     fit a Weibull(k_i, lambda_i) by maximum likelihood (scipy.stats.weibull_min).
  3. Transition probabilities: p_ij = n_ij / sum_k n_ik from empirical counts.
  4. Drift/vol: annualized mean and std of daily log returns within regime i
     (mu_i = 252 * mean, sigma_i = sqrt(252) * std).
  5. Jump loss kappa_ij: mean proportional one-step loss at i -> j transitions,
     kappa_ij = mean over transitions of max(0, 1 - S_new / S_prev).

Outputs: results/calibration.json + printed summary.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, "code")

DAYS = 252


def classify_regimes(df, roll=250, bull_thr=0.10, bear_thr=-0.10):
    close = df["close"].values
    logr = np.diff(np.log(close))
    # trailing 1y log return aligned to day t (return up to day t)
    r1y = pd.Series(np.log(close)).diff(roll).values  # NaN first `roll` days
    regime = np.zeros(len(close), dtype=int)          # 0 sideways, 1 bull, 2 bear
    for t in range(len(close)):
        v = r1y[t]
        if np.isnan(v):
            regime[t] = 0
        elif v > bull_thr:
            regime[t] = 1
        elif v < bear_thr:
            regime[t] = 2
        else:
            regime[t] = 0
    return regime, logr


def runs_of(regime):
    """Extract run lengths (in trading days) for each state."""
    runs = {0: [], 1: [], 2: []}
    n = len(regime)
    i = 0
    while i < n:
        j = i
        while j < n and regime[j] == regime[i]:
            j += 1
        runs[regime[i]].append(j - i)
        i = j
    return runs


def fit_weibull(days_list, min_obs=3):
    """Fit Weibull(k, lam) to run lengths (in years) via MLE."""
    yrs = np.array(days_list, dtype=float) / DAYS
    if len(yrs) < min_obs:
        return np.nan, np.nan
    # scipy weibull_min: shape c = k, scale = lam
    c, loc, scale = stats.weibull_min.fit(yrs, floc=0)
    return c, scale


def main():
    df = pd.read_csv("data/sp500_daily.csv", parse_dates=["date"])
    tb = pd.read_csv("data/tb3m_daily.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # risk-free: mean 3M T-bill over sample (annualized, decimal)
    tb_sample = tb[(tb["date"] >= df["date"].iloc[0]) &
                   (tb["date"] <= df["date"].iloc[-1])]
    r = float(tb_sample["rate"].mean()) / 100.0

    regime, logr = classify_regimes(df)
    runs = runs_of(regime)

    # Weibull fits (per regime)
    k = np.zeros(3)
    lam = np.zeros(3)
    for s in range(3):
        k[s], lam[s] = fit_weibull(runs[s])

    # transition counts
    trans = np.zeros((3, 3))
    for t in range(len(regime) - 1):
        i, j = regime[t], regime[t + 1]
        if i != j:
            trans[i, j] += 1
    p = np.zeros((3, 3))
    for i in range(3):
        tot = trans[i].sum()
        if tot > 0:
            p[i] = trans[i] / tot

    # drift / vol per regime (annualized), using aligned log returns
    mu = np.zeros(3)
    sigma = np.zeros(3)
    for s in range(3):
        idx = np.where(regime[:-1] == s)[0]
        if len(idx) > 5:
            r_daily = logr[idx]
            mu[s] = DAYS * r_daily.mean()
            sigma[s] = np.sqrt(DAYS) * r_daily.std(ddof=1)

    # jump loss kappa_ij at downward transitions (i -> j)
    kappa = np.zeros((3, 3))
    close = df["close"].values
    for t in range(len(regime) - 1):
        i, j = regime[t], regime[t + 1]
        if i != j:
            loss = 1.0 - close[t + 1] / close[t]
            kappa[i, j] += max(0.0, loss)
    for i in range(3):
        for j in range(3):
            if trans[i, j] > 0:
                kappa[i, j] /= trans[i, j]

    # regime fraction (state-occupancy)
    frac = np.bincount(regime, minlength=3) / len(regime)

    out = {
        "r": r,
        "k": k.tolist(), "lam": lam.tolist(),
        "p": p.tolist(), "trans_counts": trans.tolist(),
        "mu": mu.tolist(), "sigma": sigma.tolist(),
        "kappa": kappa.tolist(),
        "regime_frac": frac.tolist(),
        "n_runs": {str(s): len(runs[s]) for s in range(3)},
        "mean_run_days": {str(s): float(np.mean(runs[s])) for s in range(3)},
        "sample_start": str(df["date"].iloc[0].date()),
        "sample_end": str(df["date"].iloc[-1].date()),
        "n_days": int(len(df)),
    }
    with open("results/calibration.json", "w") as f:
        json.dump(out, f, indent=2)

    print("=== S&P 500 3-state semi-Markov calibration ===")
    print(f"sample: {out['sample_start']} -> {out['sample_end']} ({out['n_days']} days)")
    print(f"risk-free r = {r:.4f}")
    print(f"\nregime fractions (sideways/bull/bear) = "
          f"{frac[0]:.3f}/{frac[1]:.3f}/{frac[2]:.3f}")
    print(f"\nWeibull holding times:")
    names = ["sideways", "bull", "bear"]
    for s in range(3):
        print(f"  {names[s]:>9}: k={k[s]:.3f}, lam={lam[s]:.3f}y, "
              f"mean_run={np.mean(runs[s]):.1f}d, n={len(runs[s])}")
    print(f"\ntransition matrix p (row i -> col j):")
    print(np.round(p, 3))
    print(f"transition counts:")
    print(trans.astype(int))
    print(f"\ndrift mu   = {np.round(mu, 4)}")
    print(f"vol sigma  = {np.round(sigma, 4)}")
    print(f"\njump loss kappa (i->j):")
    print(np.round(kappa, 3))


if __name__ == "__main__":
    main()
