"""Generate all paper figures (PDF, SIFIN-ready)."""
import json
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

sys.path.insert(0, "code")

rcParams.update({
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.linewidth": 0.6,
    "figure.dpi": 150,
    "savefig.bbox": "tight",
})

FIG = "figures"
RES = "results"


def fig1_ifr_dfr():
    d = np.load(f"{RES}/exp1_ifr_dfr.npz")
    u = d["u"]; pi_ifr = d["pi_ifr"]; pi_dfr = d["pi_dfr"]
    # present-time slice = last stored (t=0); state 0 = bull
    pi_i = pi_ifr[-1, 0]
    pi_d = pi_dfr[-1, 0]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7))
    # IFR
    ax = axes[0]
    ax.plot(u, pi_i, lw=1.4, color="#1f77b4")
    ax.set_xlabel(r"elapsed time in bull regime $u$ (years)")
    ax.set_ylabel(r"optimal weight $\pi_1^*(u)$")
    ax.set_title("IFR (Weibull $k=2$): pre-emptive de-risking")
    ax.set_ylim(0, 1.0)
    # DFR
    ax = axes[1]
    ax.plot(u, pi_d, lw=1.4, color="#d62728")
    ax.set_xlabel(r"elapsed time in bull regime $u$ (years)")
    ax.set_title("DFR (Weibull $k=0.6$): re-entry after switch")
    ax.set_ylim(0, 1.0)
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig1_ifr_dfr.pdf")
    plt.close(fig)


def fig2_endogenous_pessimism():
    d = np.load(f"{RES}/exp2_eta_sweep.npz")
    u = d["u"]; pi = d["pi"]; theta = d["theta"]
    etas = d["etas"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7))
    ax = axes[0]
    for i, e in enumerate(etas):
        ax.plot(u, pi[i, 0], lw=1.1, label=rf"$\eta={e:g}$")
    ax.set_xlabel(r"elapsed time $u$ (years)")
    ax.set_ylabel(r"optimal weight $\pi_1^*(u)$")
    ax.set_title("De-risking steepens with ambiguity aversion")
    ax.legend(frameon=False)
    ax.set_ylim(0, 1.0)
    ax = axes[1]
    # theta for state 0 -> 1 (bull -> bear), present slice
    for i, e in enumerate(etas):
        if e > 0:
            ax.plot(u, theta[i, 0, 1], lw=1.1, label=rf"$\eta={e:g}$")
    ax.axhline(1.0, color="k", lw=0.5, ls=":")
    ax.set_xlabel(r"elapsed time $u$ (years)")
    ax.set_ylabel(r"pessimistic hazard multiplier $\theta_{12}^*(u)$")
    ax.set_title("Endogenous pessimism grows with age")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig2_endogenous_pessimism.pdf")
    plt.close(fig)


def fig3_three_state():
    d = np.load(f"{RES}/exp3_three_state.npz")
    u = d["u"]; pi = d["pi"]; theta = d["theta"]
    pi_present = pi[-1]     # (N, n_u)
    names = ["bull (1)", "sideways (2)", "bear (3)"]
    colors = ["#1f77b4", "#2ca02c", "#d62728"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7))
    ax = axes[0]
    for s in range(3):
        ax.plot(u, pi_present[s], lw=1.3, color=colors[s], label=names[s])
    ax.set_xlabel(r"elapsed time $u$ (years)")
    ax.set_ylabel(r"optimal weight $\pi_i^*(u)$")
    ax.set_title("Three-state strategies")
    ax.legend(frameon=False)
    ax.set_ylim(0, 1.0)
    ax = axes[1]
    # endogenous pessimism on the two bull-exit channels (bull -> side vs bull -> bear)
    th12 = theta[-1, 0, 1]
    th13 = theta[-1, 0, 2]
    ax.plot(u, th13, lw=1.3, color="#d62728", label=r"crash path $1\to3$")
    ax.plot(u, th12, lw=1.3, color="#2ca02c", label=r"mild path $1\to2$")
    ax.axhline(1.0, color="k", lw=0.5, ls=":")
    ax.set_xlabel(r"elapsed time $u$ (years)")
    ax.set_ylabel(r"pessimistic multiplier $\theta_{1j}^*(u)$")
    ax.set_title("Path distortion: crash exit amplified")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig3_three_state.pdf")
    plt.close(fig)


def fig4_calibrated():
    d = np.load(f"{RES}/exp4_calibrated.npz")
    u = d["u"]; pi = d["pi"]
    pi_present = pi[-1]
    names = ["sideways", "bull", "bear"]
    colors = ["#2ca02c", "#1f77b4", "#d62728"]
    fig, ax = plt.subplots(1, 1, figsize=(3.5, 2.6))
    for s in range(3):
        ax.plot(u, pi_present[s], lw=1.3, color=colors[s], label=names[s])
    ax.set_xlabel(r"elapsed time $u$ (years)")
    ax.set_ylabel(r"optimal weight $\pi_i^*(u)$")
    ax.set_title("S&P 500 calibrated strategy ($\eta=2$)")
    ax.legend(frameon=False)
    ax.set_ylim(0, 1.0)
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig4_calibrated.pdf")
    plt.close(fig)


def fig5_stress_test():
    with open(f"{RES}/stress_summary.json") as f:
        ss = json.load(f)
    names = ["Merton", "Markov", "SemiMarkov(eta=0)", "Robust(eta=2)"]
    sharpe = [ss[n]["sharpe_mean"] for n in names]
    sharpe_e = [ss[n]["sharpe_std"] for n in names]
    mdd = [ss[n]["mdd_mean"] for n in names]
    mdd_e = [ss[n]["mdd_std"] for n in names]
    term = [ss[n]["term_mean"] for n in names]
    term_e = [ss[n]["term_std"] for n in names]

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5))
    x = np.arange(len(names))
    ax = axes[0]
    ax.bar(x, sharpe, yerr=sharpe_e, color="#4c72b0", capsize=2, error_kw={"lw": 0.5})
    ax.set_xticks(x); ax.set_xticklabels(["M", "MS", "SM$_{\eta=0}$", "R$_{\eta=2}$"])
    ax.set_ylabel("Sharpe ratio")
    ax = axes[1]
    ax.bar(x, mdd, yerr=mdd_e, color="#c44e52", capsize=2, error_kw={"lw": 0.5})
    ax.set_xticks(x); ax.set_xticklabels(["M", "MS", "SM$_{\eta=0}$", "R$_{\eta=2}$"])
    ax.set_ylabel("max drawdown")
    ax = axes[2]
    ax.bar(x, term, yerr=term_e, color="#55a868", capsize=2, error_kw={"lw": 0.5})
    ax.set_xticks(x); ax.set_xticklabels(["M", "MS", "SM$_{\eta=0}$", "R$_{\eta=2}$"])
    ax.set_ylabel("terminal wealth")
    fig.suptitle("Out-of-sample stress test (misspecified crash)", y=1.02)
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig5_stress_test.pdf")
    plt.close(fig)


def fig6_hazard_evidence():
    with open(f"{RES}/calibration_monthly.json") as f:
        cal = json.load(f)
    k = np.array(cal["k"]); lam = np.array(cal["lam"])
    u = np.linspace(0.01, 5, 400)
    names = ["sideways", "bull", "bear"]
    colors = ["#2ca02c", "#1f77b4", "#d62728"]
    fig, ax = plt.subplots(1, 1, figsize=(3.5, 2.6))
    for s in range(3):
        h = (k[s] / lam[s]) * (u / lam[s]) ** (k[s] - 1.0)
        ax.plot(u, h, lw=1.3, color=colors[s],
                label=rf"{names[s]} ($k={k[s]:.2f}$)")
    ax.set_xlabel(r"elapsed time $u$ (years)")
    ax.set_ylabel(r"holding-time hazard $h_i(u)$")
    ax.set_title("Calibrated Weibull hazards")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig6_hazard.pdf")
    plt.close(fig)


if __name__ == "__main__":
    fig1_ifr_dfr()
    fig2_endogenous_pessimism()
    fig3_three_state()
    fig4_calibrated()
    fig5_stress_test()
    fig6_hazard_evidence()
    print("figures written to", FIG)
