"""
Script 1 — Discretisation schemes & their convergence.
======================================================

Demonstrates HOW an SDE is stepped through time and HOW WELL each scheme does:

  * Left panel  : one Brownian realisation simulated with Euler vs Milstein at a
                  coarse step size, against the exact GBM path. You can see the
                  schemes track the true path with different fidelity.
  * Right panel : strong error  E|X_N - X_T|  vs step size dt on log-log axes.
                  The slopes reveal the theoretical convergence orders:
                      Euler-Maruyama  ~ dt^0.5
                      Milstein        ~ dt^1.0
"""

import os
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from spp.schemes import simulate_gbm, strong_error, gbm_exact

FIG_DIR = os.path.join(os.path.dirname(__file__), "..", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# Model parameters
S0, mu, sigma, T = 100.0, 0.05, 0.30, 1.0


def sample_path_demo(ax):
    """Overlay one Euler and one Milstein path on the exact solution."""
    n_steps = 20                       # deliberately coarse to expose the error
    rng = np.random.default_rng(7)

    # build a single shared Brownian path
    dt = T / n_steps
    dW = rng.standard_normal(n_steps) * np.sqrt(dt)
    W = np.concatenate([[0], np.cumsum(dW)])
    t = np.linspace(0, T, n_steps + 1)

    # exact path sampled at the same Brownian values
    exact = gbm_exact(S0, mu, sigma, t, W)

    # Euler and Milstein driven by the SAME increments
    S_e = np.empty(n_steps + 1); S_e[0] = S0
    S_m = np.empty(n_steps + 1); S_m[0] = S0
    for n in range(n_steps):
        d = dW[n]
        S_e[n + 1] = S_e[n] + mu * S_e[n] * dt + sigma * S_e[n] * d
        S_m[n + 1] = (S_m[n] + mu * S_m[n] * dt + sigma * S_m[n] * d
                      + 0.5 * sigma**2 * S_m[n] * (d**2 - dt))

    ax.plot(t, exact, "k-", lw=2.4, label="exact GBM")
    ax.plot(t, S_e, "o--", color="tab:red", label="Euler-Maruyama")
    ax.plot(t, S_m, "s--", color="tab:blue", label="Milstein")
    ax.set_title(f"One path, coarse grid (N={n_steps} steps)")
    ax.set_xlabel("time  t"); ax.set_ylabel("S(t)")
    ax.legend(); ax.grid(alpha=0.3)


def convergence_demo(ax):
    """Strong error vs dt on log-log axes; fit and report empirical slopes."""
    n_paths = 20000
    step_counts = np.array([8, 16, 32, 64, 128, 256])
    dts = T / step_counts

    err = {"euler": [], "milstein": []}
    for scheme in err:
        for N in step_counts:
            # shared seed per N so both schemes see the same noise
            rng = np.random.default_rng(12345)
            err[scheme].append(
                strong_error(S0, mu, sigma, T, N, n_paths, scheme, rng=rng)
            )

    slopes = {}
    for scheme, color, marker in [("euler", "tab:red", "o"),
                                  ("milstein", "tab:blue", "s")]:
        e = np.array(err[scheme])
        slope = np.polyfit(np.log(dts), np.log(e), 1)[0]
        slopes[scheme] = slope
        ax.loglog(dts, e, marker + "-", color=color,
                  label=f"{scheme}  (slope {slope:.2f})")

    # reference triangles for orders 0.5 and 1.0
    ax.loglog(dts, err["euler"][0] * (dts / dts[0]) ** 0.5, "k:", alpha=0.6,
              label="ref slope 0.5")
    ax.loglog(dts, err["milstein"][0] * (dts / dts[0]) ** 1.0, "k--", alpha=0.6,
              label="ref slope 1.0")

    ax.set_title("Strong convergence:  E|X_N - X_T|  vs  dt")
    ax.set_xlabel("time step  dt"); ax.set_ylabel("strong error")
    ax.legend(fontsize=8); ax.grid(alpha=0.3, which="both")
    return slopes


def main():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    sample_path_demo(ax1)
    slopes = convergence_demo(ax2)
    fig.suptitle("Euler-Maruyama vs Milstein on geometric Brownian motion",
                 fontweight="bold")
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "01_discretization_schemes.png")
    fig.savefig(out, dpi=130)
    print(f"  empirical strong-convergence slopes: "
          f"Euler={slopes['euler']:.2f} (theory 0.5), "
          f"Milstein={slopes['milstein']:.2f} (theory 1.0)")
    print(f"  saved -> {out}")


if __name__ == "__main__":
    main()
