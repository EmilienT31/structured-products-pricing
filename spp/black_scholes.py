"""
Black-Scholes closed-form formulas.
===================================

Under the Black-Scholes model the underlying follows the SDE (risk-neutral)

        dS_t = r S_t dt + sigma S_t dW_t                       (geometric Brownian motion)

This has a *known* exact solution, which is exactly why we use it as the
reference ("ground truth") against which the Monte-Carlo and finite-difference
pricers are benchmarked.  A European call/put has a closed-form price, so any
difference a numerical method shows is pure *numerical error*.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq


def d1_d2(S, K, r, sigma, T, q=0.0):
    """The two standard Black-Scholes auxiliary quantities."""
    S, K, sigma, T = map(np.asarray, (S, K, sigma, T))
    vol_sqrt_T = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / vol_sqrt_T
    d2 = d1 - vol_sqrt_T
    return d1, d2


def bs_price(S, K, r, sigma, T, option="call", q=0.0):
    """
    Closed-form Black-Scholes price of a European option.

    Parameters
    ----------
    S : spot price
    K : strike
    r : continuously-compounded risk-free rate
    sigma : volatility (annualised)
    T : time to maturity in years
    option : 'call' or 'put'
    q : continuous dividend yield
    """
    d1, d2 = d1_d2(S, K, r, sigma, T, q)
    disc_r = np.exp(-r * T)
    disc_q = np.exp(-q * T)
    if option == "call":
        return S * disc_q * norm.cdf(d1) - K * disc_r * norm.cdf(d2)
    elif option == "put":
        return K * disc_r * norm.cdf(-d2) - S * disc_q * norm.cdf(-d1)
    raise ValueError("option must be 'call' or 'put'")


def bs_vega(S, K, r, sigma, T, q=0.0):
    """Sensitivity of the price to volatility (needed for IV inversion)."""
    d1, _ = d1_d2(S, K, r, sigma, T, q)
    return S * np.exp(-q * T) * norm.pdf(d1) * np.sqrt(T)


def implied_vol(price, S, K, r, T, option="call", q=0.0,
                lo=1e-4, hi=5.0):
    """
    Invert the Black-Scholes formula to recover the *implied volatility*:
    the single sigma that reproduces a given option price.

    A volatility *surface* is just this number computed for every
    (strike, maturity) pair — which is what a desk calibrates a model to.

    Uses Brent's method (a robust bracketing root-finder) on
        f(sigma) = BS_price(sigma) - market_price.
    """
    intrinsic = max(
        (S * np.exp(-q * T) - K * np.exp(-r * T)) if option == "call"
        else (K * np.exp(-r * T) - S * np.exp(-q * T)),
        0.0,
    )
    if price <= intrinsic + 1e-12:
        return np.nan  # price below intrinsic -> no valid IV

    def objective(sigma):
        return bs_price(S, K, r, sigma, T, option, q) - price

    try:
        return brentq(objective, lo, hi, maxiter=200, xtol=1e-8)
    except ValueError:
        return np.nan
