"""
Script 3 — Calibrating Heston to a mock vol surface.
====================================================

The desk's first job: choose a model and fit it to the market.  Here we

  1. generate a MOCK implied-vol surface from a known "true" Heston parameter
     set (so we have ground truth), with a touch of quote noise;
  2. calibrate Heston back to that surface by minimising the RMSE of implied
     vols, using two optimisers:
         - least_squares  (local, Trust-Region / Levenberg-Marquardt)
         - differential_evolution (global, population-based);
  3. plot the market vs fitted smiles, the per-point error, and how well each
     optimiser recovered the true parameters.
"""

import os
import time
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from spp.heston import HestonParams, heston_call_price
from spp.black_scholes import implied_vol
from spp.calibration import (
    make_mock_surface, rmse,
    calibrate_least_squares, calibrate_differential_evolution,
)

FIG_DIR = os.path.join(os.path.dirname(__file__), "..", "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def model_surface_iv(surface, p: HestonParams):
    """Implied vols produced by a Heston parameter set on the surface grid."""
    iv = np.empty_like(surface.iv)
    for it, T in enumerate(surface.maturities):
        for ik, K in enumerate(surface.strikes):
            price = heston_call_price(surface.S0, K, surface.r, T, p)
            iv[it, ik] = implied_vol(price, surface.S0, K, surface.r, T, "call")
    return iv


def main():
    true_params = HestonParams(v0=0.04, kappa=1.5, theta=0.05, xi=0.4, rho=-0.6)
    surface = make_mock_surface(true_params=true_params, noise_bps=10.0, seed=1)
    print(f"  true params: {true_params}")
    print(f"  mock surface: {len(surface.maturities)} maturities x "
          f"{len(surface.strikes)} strikes")

    # ---- calibrate -------------------------------------------------------
    t0 = time.time()
    p_ls, res_ls = calibrate_least_squares(surface)
    t_ls = time.time() - t0
    rmse_ls = rmse(p_ls.as_array(), surface)

    t0 = time.time()
    p_de, res_de = calibrate_differential_evolution(surface, maxiter=30)
    t_de = time.time() - t0
    rmse_de = rmse(p_de.as_array(), surface)

    print(f"  least_squares          : RMSE={rmse_ls*100:.4f} vol-pts  "
          f"({t_ls:.1f}s)  -> {p_ls}")
    print(f"  differential_evolution : RMSE={rmse_de*100:.4f} vol-pts  "
          f"({t_de:.1f}s)  -> {p_de}")

    # ---- figure ----------------------------------------------------------
    fig = plt.figure(figsize=(16, 9))
    gs = fig.add_gridspec(2, 3)

    fitted_iv = model_surface_iv(surface, p_ls)

    # (1) smiles: market vs fit, a few maturities
    ax = fig.add_subplot(gs[0, 0])
    cmap = plt.cm.viridis(np.linspace(0, 0.85, len(surface.maturities)))
    for it, T in enumerate(surface.maturities):
        ax.plot(surface.strikes, surface.iv[it] * 100, "o", color=cmap[it],
                ms=4, label=f"mkt T={T:g}")
        ax.plot(surface.strikes, fitted_iv[it] * 100, "-", color=cmap[it],
                lw=1.5)
    ax.set_title("Market (dots) vs calibrated Heston (lines)")
    ax.set_xlabel("strike K"); ax.set_ylabel("implied vol (%)")
    ax.legend(fontsize=7, ncol=2); ax.grid(alpha=0.3)

    # (2) calibration error heatmap (vol points)
    ax = fig.add_subplot(gs[0, 1])
    err = (fitted_iv - surface.iv) * 100
    im = ax.imshow(err, aspect="auto", cmap="RdBu_r",
                   vmin=-np.nanmax(np.abs(err)), vmax=np.nanmax(np.abs(err)),
                   extent=[surface.strikes[0], surface.strikes[-1],
                           surface.maturities[-1], surface.maturities[0]])
    ax.set_title(f"Fit error (model-market), vol-pts\nRMSE={rmse_ls*100:.3f}")
    ax.set_xlabel("strike K"); ax.set_ylabel("maturity T")
    fig.colorbar(im, ax=ax)

    # (3) parameter recovery
    ax = fig.add_subplot(gs[0, 2])
    labels = ["v0", "kappa", "theta", "xi", "rho"]
    x = np.arange(len(labels)); w = 0.27
    ax.bar(x - w, true_params.as_array(), w, label="true", color="black")
    ax.bar(x, p_ls.as_array(), w, label="least_squares", color="tab:blue")
    ax.bar(x + w, p_de.as_array(), w, label="diff. evolution", color="tab:green")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_title("Recovered parameters vs truth")
    ax.legend(fontsize=8); ax.grid(alpha=0.3, axis="y")

    # (4) convergence of the optimisers (RMSE vs iteration, least_squares)
    ax = fig.add_subplot(gs[1, :2])
    # re-run least_squares logging the objective per evaluation
    from spp.calibration import iv_residuals
    history = []

    def logged(p):
        rr = iv_residuals(p, surface)
        history.append(np.sqrt(np.mean(rr**2)) * 100)
        return rr

    from scipy.optimize import least_squares
    from spp.calibration import PARAM_BOUNDS
    least_squares(logged, np.array([0.03, 1.0, 0.03, 0.5, -0.3]),
                  bounds=PARAM_BOUNDS, method="trf", xtol=1e-10, ftol=1e-10)
    ax.semilogy(history, "o-", color="tab:blue")
    ax.set_title("least_squares: RMSE vs function evaluation")
    ax.set_xlabel("evaluation"); ax.set_ylabel("RMSE (vol-pts)")
    ax.grid(alpha=0.3, which="both")

    # (5) summary text
    ax = fig.add_subplot(gs[1, 2]); ax.axis("off")
    txt = (
        "CALIBRATION SUMMARY\n"
        "-------------------\n"
        f"surface: {len(surface.maturities)}x{len(surface.strikes)} "
        "(T x K) implied vols\n"
        "objective: RMSE of implied vol\n\n"
        f"least_squares (local):\n"
        f"   RMSE = {rmse_ls*100:.3f} vol-pts,  {t_ls:.1f}s\n\n"
        f"diff. evolution (global):\n"
        f"   RMSE = {rmse_de*100:.3f} vol-pts,  {t_de:.1f}s\n\n"
        "Local LM is fast given a sane guess;\n"
        "global DE is slower but needs none."
    )
    ax.text(0.0, 0.95, txt, va="top", family="monospace", fontsize=10)

    fig.suptitle("Calibrating the Heston model to a mock vol surface",
                 fontweight="bold")
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "03_calibration.png")
    fig.savefig(out, dpi=130)
    print(f"  saved -> {out}")


if __name__ == "__main__":
    main()
