"""
Model calibration to a (mock) implied-volatility surface.
=========================================================

This is the first half of the desk workflow: pick a model and find the
parameters that best reproduce the market.  The recipe:

    1. Take the market as a grid of implied volatilities over
       (strike, maturity)  — the **vol surface**.
    2. For a candidate parameter set, compute the model's option prices
       (here: Heston semi-analytical) and convert them to implied vols.
    3. Measure the mismatch with a **root-mean-squared error (RMSE)**.
    4. Let an **optimisation algorithm** search the parameter space to
       minimise that RMSE.

We compare two standard optimisers:
    * `least_squares` (Trust-Region / Levenberg-Marquardt) — a fast *local*
      gradient method that loves least-squares residuals; needs a decent
      starting guess.
    * `differential_evolution` — a *global*, derivative-free, population search
      that is slower but robust to poor starting points and local minima.

Because we *generate* the mock surface from a known "true" Heston parameter
set, we can check how close the calibration recovers it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares, differential_evolution

from .black_scholes import implied_vol
from .heston import HestonParams, heston_call_price


# ---------------------------------------------------------------------------
# Mock market data
# ---------------------------------------------------------------------------
@dataclass
class MarketSurface:
    S0: float
    r: float
    strikes: np.ndarray        # (n_K,)
    maturities: np.ndarray     # (n_T,)
    iv: np.ndarray             # (n_T, n_K) implied vols
    true_params: HestonParams | None = None


def make_mock_surface(S0=100.0, r=0.02,
                      strikes=None, maturities=None,
                      true_params=None, noise_bps=0.0, seed=0) -> MarketSurface:
    """
    Build a synthetic vol surface from a known Heston parameter set.

    A little optional noise (in volatility basis points) mimics the fact that
    real market quotes are imperfect, so a perfect fit is neither possible nor
    desirable.  Returns implied vols, which is what desks actually quote.
    """
    rng = np.random.default_rng(seed)
    if strikes is None:
        strikes = np.linspace(80, 120, 9)
    if maturities is None:
        maturities = np.array([0.25, 0.5, 1.0, 1.5, 2.0])
    if true_params is None:
        true_params = HestonParams(v0=0.04, kappa=1.5, theta=0.05,
                                    xi=0.3, rho=-0.6)

    iv = np.empty((len(maturities), len(strikes)))
    for it, T in enumerate(maturities):
        for ik, K in enumerate(strikes):
            price = heston_call_price(S0, K, r, T, true_params)
            sigma = implied_vol(price, S0, K, r, T, option="call")
            iv[it, ik] = sigma
    if noise_bps > 0:
        iv = iv + rng.normal(0.0, noise_bps * 1e-4, iv.shape)

    return MarketSurface(S0, r, np.asarray(strikes), np.asarray(maturities),
                         iv, true_params)


# ---------------------------------------------------------------------------
# Objective function
# ---------------------------------------------------------------------------
def iv_residuals(param_array, surface: MarketSurface):
    """
    Flat vector of (model_iv - market_iv) over the whole surface.

    `least_squares` works directly on this residual vector; scalar optimisers
    use its root-mean-square (see `rmse`).
    """
    p = HestonParams.from_array(param_array)
    res = []
    for it, T in enumerate(surface.maturities):
        for ik, K in enumerate(surface.strikes):
            price = heston_call_price(surface.S0, K, surface.r, T, p)
            model_iv = implied_vol(price, surface.S0, K, surface.r, T, "call")
            mkt_iv = surface.iv[it, ik]
            if np.isnan(model_iv) or np.isnan(mkt_iv):
                res.append(0.0)
            else:
                res.append(model_iv - mkt_iv)
    return np.asarray(res)


def rmse(param_array, surface: MarketSurface):
    """Root-mean-squared implied-vol error — the scalar objective."""
    r = iv_residuals(param_array, surface)
    return np.sqrt(np.mean(r**2))


# Parameter order: [v0, kappa, theta, xi, rho]
PARAM_BOUNDS = (
    np.array([0.005, 0.10, 0.005, 0.05, -0.95]),   # lower
    np.array([0.20, 6.00, 0.20, 1.50, 0.0]),       # upper
)


def calibrate_least_squares(surface: MarketSurface, x0=None, verbose=False):
    """Local Levenberg-Marquardt / Trust-Region calibration."""
    if x0 is None:
        x0 = np.array([0.03, 1.0, 0.03, 0.5, -0.3])   # deliberately off-true
    result = least_squares(
        iv_residuals, x0, args=(surface,),
        bounds=PARAM_BOUNDS, method="trf",
        xtol=1e-10, ftol=1e-10, verbose=2 if verbose else 0,
    )
    return HestonParams.from_array(result.x), result


def calibrate_differential_evolution(surface: MarketSurface, seed=0, maxiter=40):
    """Global, derivative-free calibration (no starting guess needed)."""
    bounds = list(zip(PARAM_BOUNDS[0], PARAM_BOUNDS[1]))
    result = differential_evolution(
        rmse, bounds, args=(surface,),
        seed=seed, maxiter=maxiter, tol=1e-8,
        polish=True, updating="deferred", workers=1,
    )
    return HestonParams.from_array(result.x), result
