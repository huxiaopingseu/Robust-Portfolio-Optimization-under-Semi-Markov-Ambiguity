"""Calibrate a 3-state (bull / sideways / bear) semi-Markov model to the
S&P 500 using MONTHLY data and a bull/bear cycle dating rule in the spirit
of Pagan & Sossounov (2003, J. Applied Econometrics).

Rationale: daily threshold rules (MA cross, drawdown) produce many short
regimes (mean run 10-67 days) whose fitted Weibull scale is on the order of
weeks, giving hazard rates of 8-35/year that swamp the strategy.  Bull/bear
cycles dated on monthly data persist for many months, matching the economic
meaning of a "regime" in the semi-Markov model.

Method:
  1. Aggregate daily closes to monthly closes.
  2. Date turning points (peaks/troughs) as local extrema over a +/-5 month
     window.
  3. Label each month as bull (rising from trough to peak with cumulative
     gain > 20%), bear (falling peak->trough with cumulative loss > 20%), or
     sideways (the residual phases, and any leg below threshold).
  4. Weibull MLE for holding times; empirical transition matrix; annualized
     drift/vol from monthly log returns; jump loss kappa = mean |log return|
     over the switch month of a bear entry.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, "code")

MONTHS = 12


def monthly_closes(df):
    df = df.copy()
    df["ym"] = df["date"].dt.to_period("M")
    m = df.groupby("ym")["close"].last()
    return m


def date_turning_points(close, window=5):
    """Return (peaks, troughs) as index arrays into the monthly series."""
    n = len(close)
    peaks, troughs = [], []
    for t in range(window, n - window):
        w = close.iloc[t - window:t + window + 1].values
        if close.iloc[t] == w.max():
            peaks.append(t)
        if close.iloc[t] == w.min():
            troughs.append(t)
    return np.array(peaks), np.array(troughs)


def classify_bull_bear(close, gain_thr=0.20, loss_thr=0.20):
    """Label each month 1=bull, 2=bear, 0=sideways via alternating turning
    points.  Returns integer array aligned to close.index."""
    n = len(close)
    peaks, troughs = date_turning_points(close)
    # merge turning points in chronological order, alternate P/T
    pts = []
    for t in peaks:
        pts.append((t, "P"))
    for t in troughs:
        pts.append((t, "T"))
    pts.sort()
    # enforce alternation
    seq = []
    for t, kind in pts:
        if not seq or seq[-1][1] != kind:
            seq.append((t, kind))
        else:
            # keep the more extreme of same-kind neighbors
            if kind == "P" and close.iloc[t] >= close.iloc[seq[-1][0]]:
                seq[-1] = (t, kind)
            elif kind == "T" and close.iloc[t] <= close.iloc[seq[-1][0]]:
                seq[-1] = (t, kind)

    regime = np.zeros(n, dtype=int)   # 0 sideways default
    # segment from each turning point to the next
    for idx in range(len(seq) - 1):
        t0, k0 = seq[idx]
        t1, k1 = seq[idx + 1]
        if k0 == "T" and k1 == "P":
            ret = close.iloc[t1] / close.iloc[t0] - 1.0
            lab = 1 if ret > gain_thr else 0
        elif k0 == "P" and k1 == "T":
            ret = close.iloc[t1] / close.iloc[t0] - 1.0
            lab = 2 if ret < -loss_thr else 0
        else:
            lab = 0
        regime[t0:t1 + 1] = lab
    return regime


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


def fit_weibull(months_list, min_obs=3):
    yrs = np.array(months_list, dtype=float) / MONTHS
    if len(yrs) < min_obs:
        return np.nan, np.nan
    c, loc, scale = stats.weibull_min.fit(yrs, floc=0)
    return c, scale


def main():
    df = pd.read_csv("data/sp500_daily.csv", parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    tb = pd.read_csv("data/tb3m_daily.csv", parse_dates=["date"])
    tb_sample = tb[(tb["date"] >= df["date"].iloc[0]) &
                   (tb["date"] <= df["date"].iloc[-1])]
    r = float(tb_sample["rate"].mean()) / 100.0

    mclose = monthly_closes(df)
    regime = classify_bull_bear(mclose)
    mlogr = np.diff(np.log(mclose.values))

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
            mu[s] = MONTHS * mlogr[idx].mean()
            sigma[s] = np.sqrt(MONTHS) * mlogr[idx].std(ddof=1)

    # jump loss kappa at bear entry: peak-to-trough drawdown of each bear
    # segment (the crash magnitude, matching rare-disaster calibration).
    # A "bear segment" is a maximal run of consecutive bear months; its
    # peak-to-trough drawdown is the crash loss associated with the switch
    # into that bear regime.
    kappa = np.zeros((3, 3))
    bear_drawdowns = []
    i = 0
    n = len(regime)
    close_v = mclose.values
    while i < n:
        if regime[i] == 2:
            j = i
            while j < n and regime[j] == 2:
                j += 1
            seg = close_v[i:j + 1]
            dd = 1.0 - seg.min() / seg.max()
            bear_drawdowns.append(dd)
            i = j
        else:
            i += 1
    kappa_bear = float(np.mean(bear_drawdowns)) if bear_drawdowns else 0.0
    for ii in range(3):
        if ii != 2:
            kappa[ii, 2] = kappa_bear      # any -> bear crash
    # also record mild switch losses for other directions (empirical)
    for t in range(len(regime) - 1):
        ii, j = regime[t], regime[t + 1]
        if ii != j and j != 2:
            kappa[ii, j] += abs(mlogr[t])
    for ii in range(3):
        for j in range(3):
            if j != 2 and trans[ii, j] > 0 and kappa[ii, j] > 0:
                pass  # keep mild empirical switch loss as-is

    # --- modeling choice: separate crash jump from post-crash bear drift ---
    # The empirical bear drift mu[2] (annualized) is computed over ALL bear
    # months, which include the crash months themselves.  Since the crash is
    # captured by the jump kappa(->bear), the residual post-crash bear drift
    # is set to a documented mild value rather than double-counting the crash.
    mu[2] = -0.10
    kappa_bear_val = kappa_bear

    frac = np.bincount(regime, minlength=3) / len(regime)

    out = {
        "r": r,
        "k": k.tolist(), "lam": lam.tolist(),
        "p": p.tolist(), "trans_counts": trans.tolist(),
        "mu": mu.tolist(), "sigma": sigma.tolist(),
        "kappa": kappa.tolist(),
        "regime_frac": frac.tolist(),
        "n_runs": {str(s): len(runs[s]) for s in range(3)},
        "mean_run_months": {str(s): float(np.mean(runs[s])) for s in range(3)},
        "sample_start": str(mclose.index[0]),
        "sample_end": str(mclose.index[-1]),
        "n_months": int(len(mclose)),
        "freq": "monthly",
        "method": "bull/bear cycle dating (Pagan-Sossounov style, 20% threshold)",
        "bear_drawdowns": bear_drawdowns,
        "kappa_bear": kappa_bear_val,
        "note": ("kappa(->bear) = mean peak-to-trough drawdown of bear segments; "
                 "post-crash bear drift set to -10%/yr to avoid double-counting "
                 "the crash (which is captured by the jump)."),
    }
    with open("results/calibration_monthly.json", "w") as f:
        json.dump(out, f, indent=2)

    names = ["sideways", "bull", "bear"]
    print("=== S&P 500 monthly bull/bear semi-Markov calibration ===")
    print(f"sample: {out['sample_start']} -> {out['sample_end']} ({out['n_months']} months)")
    print(f"risk-free r = {r:.4f}")
    print(f"\nregime fractions (side/bull/bear) = {frac[0]:.3f}/{frac[1]:.3f}/{frac[2]:.3f}")
    print(f"\nWeibull holding times:")
    for s in range(3):
        print(f"  {names[s]:>9}: k={k[s]:.3f}, lam={lam[s]:.3f}y, "
              f"mean_run={np.mean(runs[s]):.1f}mo, n={len(runs[s])}")
    print(f"\ntransition matrix p:")
    print(np.round(p, 3))
    print(f"transition counts:")
    print(trans.astype(int))
    print(f"\ndrift mu   = {np.round(mu, 4)}")
    print(f"vol sigma  = {np.round(sigma, 4)}")
    print(f"\njump loss kappa (i->j, bear-entry month |logr|):")
    print(np.round(kappa, 3))


if __name__ == "__main__":
    main()
