"""Third regime classifier: 200-day moving average with slope (trend) filter.

bull  = close > MA200 and MA200 rising
bear  = close < MA200 and MA200 falling
side  = otherwise (either near the MA or trend reversing)

This forward-looking trend filter yields more sensible regime drifts
(bear drift ~ 0 or negative) than the trailing-return / drawdown rules.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, "code")

DAYS = 252


def classify_ma(df, ma=200, slope=20, band=0.0):
    close = df["close"].values
    logr = np.diff(np.log(close))
    ma_series = pd.Series(close).rolling(ma, min_periods=ma).mean().values
    slope_series = (pd.Series(ma_series).diff(slope)).values
    regime = np.zeros(len(close), dtype=int)
    for t in range(len(close)):
        if np.isnan(ma_series[t]):
            regime[t] = 0
            continue
        above = close[t] > ma_series[t] * (1 + band)
        below = close[t] < ma_series[t] * (1 - band)
        rising = (not np.isnan(slope_series[t])) and slope_series[t] > 0
        falling = (not np.isnan(slope_series[t])) and slope_series[t] < 0
        if above and rising:
            regime[t] = 1
        elif below and falling:
            regime[t] = 2
        else:
            regime[t] = 0
    return regime, logr


def runs_of(regime):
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
    yrs = np.array(days_list, dtype=float) / DAYS
    if len(yrs) < min_obs:
        return np.nan, np.nan
    c, loc, scale = stats.weibull_min.fit(yrs, floc=0)
    return c, scale


def summarize(tag, df, regime, logr, r):
    runs = runs_of(regime)
    k = np.zeros(3); lam = np.zeros(3)
    for s in range(3):
        k[s], lam[s] = fit_weibull(runs[s])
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
    mu = np.zeros(3); sigma = np.zeros(3)
    for s in range(3):
        idx = np.where(regime[:-1] == s)[0]
        if len(idx) > 5:
            mu[s] = DAYS * logr[idx].mean()
            sigma[s] = np.sqrt(DAYS) * logr[idx].std(ddof=1)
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
    frac = np.bincount(regime, minlength=3) / len(regime)

    names = ["sideways", "bull", "bear"]
    print(f"\n=== {tag} ===")
    print(f"fractions (side/bull/bear) = {frac[0]:.3f}/{frac[1]:.3f}/{frac[2]:.3f}")
    for s in range(3):
        print(f"  {names[s]:>9}: k={k[s]:.3f}, lam={lam[s]:.3f}y, "
              f"mean_run={np.mean(runs[s]):.1f}d, n={len(runs[s])}")
    print(f"transition matrix p:")
    print(np.round(p, 3))
    print(f"drift mu   = {np.round(mu, 4)}")
    print(f"vol sigma  = {np.round(sigma, 4)}")
    print(f"jump loss kappa (i->j):")
    print(np.round(kappa, 3))

    return {
        "tag": tag, "r": r, "k": k.tolist(), "lam": lam.tolist(),
        "p": p.tolist(), "trans_counts": trans.tolist(),
        "mu": mu.tolist(), "sigma": sigma.tolist(),
        "kappa": kappa.tolist(), "regime_frac": frac.tolist(),
        "n_runs": {str(s): len(runs[s]) for s in range(3)},
        "mean_run_days": {str(s): float(np.mean(runs[s])) for s in range(3)},
    }


def main():
    df = pd.read_csv("data/sp500_daily.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    tb = pd.read_csv("data/tb3m_daily.csv", parse_dates=["date"])
    tb_sample = tb[(tb["date"] >= df["date"].iloc[0]) &
                   (tb["date"] <= df["date"].iloc[-1])]
    r = float(tb_sample["rate"].mean()) / 100.0

    regime, logr = classify_ma(df)
    res = summarize("MA200+slope classification", df, regime, logr, r)
    with open("results/calibration_ma.json", "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
