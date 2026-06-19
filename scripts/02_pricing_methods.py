"""
Script 2 — Three ways to price the same option, and their errors.
=================================================================

We price ONE European call (S0=100, K=100, r=2%, sigma=20%, T=1) three ways
and compare against the closed-form Black-Scholes value (the exact truth):

  * Panel A : Monte-Carlo error vs number of paths N.  Shows the
              statistical  ~ 1/sqrt(N)  convergence and the shrinking
              confidence band.  Antithetic variates lower the constant.
  * Panel B : Finite-difference error vs grid resolution for the explicit,
              implicit and Crank-Nicolson schemes.  Crank-Nicolson converges
              fastest (2nd order in time); the explicit scheme is only stable
              when the time step is small enough.
  * Panel C : the converged price from each method next to the analytic value
              — a sanity check that all three agree.
"""

import os
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from spp.black_scholes import bs_price
from spp.monte_carlo import mc_price_exact
from spp.finite_difference import fd_price

FIG_DIR = os.path.join(os.path.dirname(__file__), "..", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

S0, K, r, sigma, T = 100.0, 100.0, 0.02, 0.20, 1.0
EXACT = bs_price(S0, K, r, sigma, T, "call")


def mc_convergence(ax):
    Ns = np.array([500, 1000, 2000, 5000, 10000, 20000, 50000, 100000, 200000])
    for anti, color, label in [(False, "tab:red", "plain MC"),
                               (True, "tab:blue", "antithetic MC")]:
        errs, halfband = [], []
        for N in Ns:
            rng = np.random.default_rng(2024)
            price, se = mc_price_exact(S0, K, r, sigma, T, N,
                                       antithetic=anti, rng=rng)
            errs.append(abs(price - EXACT))
            halfband.append(1.96 * se)
        ax.loglog(Ns, errs, "o-", color=color, label=f"{label} |error|")
        ax.loglog(Ns, halfband, ":", color=color, alpha=0.6,
                  label=f"{label} 95% band")

    ref = errs[0] * (Ns / Ns[0]) ** -0.5
    ax.loglog(Ns, ref, "k--", alpha=0.6, label="ref slope -0.5")
    ax.set_title("A. Monte-Carlo error vs #paths")
    ax.set_xlabel("number of paths  N"); ax.set_ylabel("absolute price error")
    ax.legend(fontsize=8); ax.grid(alpha=0.3, which="both")


def fd_convergence(ax):
    grids = np.array([20, 40, 80, 160, 320])      # M = N = grid
    for theta, name, color in [(0.0, "explicit", "tab:green"),
                               (1.0, "implicit", "tab:orange"),
                               (0.5, "Crank-Nicolson", "tab:purple")]:
        errs = []
        for g in grids:
            # explicit scheme needs many time steps to stay stable -> scale N up
            N = g if theta != 0.0 else max(g, int(2.2 * g**2 * sigma**2 * T))
            try:
                price = fd_price(S0, K, r, sigma, T, "call",
                                 theta=theta, M=g, N=N)
                errs.append(abs(price - EXACT))
            except Exception:
                errs.append(np.nan)
        ax.loglog(grids, errs, "o-", color=color, label=name)

    ax.set_title("B. Finite-difference error vs grid size")
    ax.set_xlabel("spatial steps  M"); ax.set_ylabel("absolute price error")
    ax.legend(fontsize=8); ax.grid(alpha=0.3, which="both")


def summary_bars(ax):
    rng = np.random.default_rng(1)
    mc, mc_se = mc_price_exact(S0, K, r, sigma, T, 500000,
                               antithetic=True, rng=rng)
    fd = fd_price(S0, K, r, sigma, T, "call", theta=0.5, M=400, N=400)
    names = ["Black-Scholes\n(exact)", "Monte-Carlo\n(500k, anti)",
             "Crank-Nicolson\nFD (400x400)"]
    vals = [EXACT, mc, fd]
    bars = ax.bar(names, vals, color=["black", "tab:blue", "tab:purple"])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.05, f"{v:.4f}",
                ha="center", fontsize=9)
    ax.set_ylim(min(vals) - 0.5, max(vals) + 0.5)
    ax.set_title("C. Converged prices agree")
    ax.set_ylabel("call price")
    print(f"  exact={EXACT:.5f}  MC={mc:.5f} (+/-{1.96*mc_se:.5f})  CN-FD={fd:.5f}")


def main():
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))
    mc_convergence(axes[0])
    fd_convergence(axes[1])
    summary_bars(axes[2])
    fig.suptitle("Pricing a European call three ways — error comparison",
                 fontweight="bold")
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "02_pricing_methods.png")
    fig.savefig(out, dpi=130)
    print(f"  saved -> {out}")


if __name__ == "__main__":
    main()
