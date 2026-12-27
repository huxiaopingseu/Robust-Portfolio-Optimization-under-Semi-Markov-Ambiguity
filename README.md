# Robust Portfolio Optimization under Semi-Markov Ambiguity

Code, data, and figures for the paper

> **Robust Portfolio Optimization under Semi-Markov Ambiguity: Endogenous
> Pessimism and Pre-emptive De-risking** (SIAM Journal on Financial Mathematics)

## Overview

We study a robust portfolio problem in which the market regime follows a
continuous-time semi-Markov chain whose holding-time distributions are
imprecisely estimated.  The investor has logarithmic utility and multiplier
preferences (Hansen--Sargent robust control): an adversarial Nature perturbs
both the holding-time hazard rates (timing ambiguity) and the distribution of
the proportional loss realized when the regime turns (severity ambiguity).

Log utility separates the value function additively in wealth,
$J(t,x,i,u)=\ln x+g_i(t,u)$, where $u$ is the time elapsed in regime $i$.
The min--max game collapses to a system of $N$ coupled nonlocal transport
equations in $(t,u)$.  The worst-case distortion has a closed form: an
Esscher tilt of the jump-size distribution times an endogenous pessimistic
hazard multiplier $\theta_{ij}^*(t,u)=\exp(-\eta[g_j(t,0)-g_i(t,u)])$.  The
paper proves well-posedness (unique viscosity solution, valid worst-case
measure, unique optimal weight), characterizes the IFR-versus-DFR comparative
statics that drive pre-emptive de-risking, and calibrates a three-state
(bull / sideways / bear) model to monthly S&P 500 data.

## Repository layout

```
code/
  model.py               # semi-Markov model primitives (Weibull hazards, jump moments)
  solver.py              # HJB-Isaacs solver: method of characteristics + IMEX + Newton
  calibrate.py           # 3-state calibration, trailing-return classification
  calibrate_drawdown.py  # 3-state calibration, drawdown classification
  calibrate_ma.py        # 3-state calibration, MA200+slope classification
  calibrate_monthly.py   # 3-state calibration, monthly bull/bear cycle dating (used in paper)
  stress_test.py         # numba Monte Carlo out-of-sample stress test
  download_data.py       # fetch S&P 500 (Sina) and 3M T-bill (FRED)
  run_experiments.py     # end-to-end experiment runner (produces results/)
  make_figures.py        # renders the paper figures from results/
  sanity_check.py        # analytic checks (Merton limit, eta -> 0, crash de-risking)
data/
  sp500_daily.csv        # S&P 500 daily close, 2004-01-02 -> 2026-12-24 (Sina Finance)
  tb3m_daily.csv         # 3-month Treasury bill rate, daily (FRED DTB3)
results/                 # numeric outputs (npz + json) consumed by make_figures.py
figures/                 # paper figures (PDF)
```

## Requirements

Python 3.12 with `numpy`, `scipy`, `matplotlib`, `pandas`, and `numba`.

## Quick start

Download the data (or use the committed CSVs in `data/`):

```bash
python code/download_data.py
```

Run the full experiment suite (solves the HJB--Isaacs system, calibrates the
three-state model, and runs the out-of-sample stress test):

```bash
python code/run_experiments.py
```

Render the paper figures:

```bash
python code/make_figures.py
```

A single two-state solve with ~1600 age-grid points and 1000 time steps takes
on the order of one second.

## Data sources

- S&P 500 index: Sina Finance U.S. index daily endpoint (`.INX`),
  2004-01-02 to 2026-12-24.
- Risk-free rate: 3-month Treasury bill, FRED series DTB3, daily.

No third-party or proprietary data are used.

## License

MIT
