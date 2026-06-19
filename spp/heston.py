"""
The Heston stochastic-volatility model.
=======================================

Black-Scholes assumes a *constant* volatility, so it cannot reproduce the
volatility *smile/skew* seen across strikes and maturities.  The Heston model
makes variance itself stochastic:

        dS_t = r S_t dt + sqrt(v_t) S_t dW^S_t
        dv_t = kappa (theta - v_t) dt + xi sqrt(v_t) dW^v_t
        d<W^S, W^v>_t = rho dt

    v_t     : instantaneous variance (mean-reverting, CIR process)
    kappa   : speed of mean reversion
    theta   : long-run variance
    xi      : vol-of-vol (volatility of the variance)
    rho     : correlation between spot and variance shocks (drives the skew)
    v0      : initial variance

Why it matters for calibration: Heston has a **semi-analytical** price via its
characteristic function, so the price of every option on the surface can be
evaluated fast inside an optimisation loop.  That is what makes calibrating its
5 parameters to a whole vol surface practical.

This module provides:
    * `heston_call_price`  — semi-analytical price (Heston 1993, "little trap"
      numerically-stable formulation), used by the calibrator.
    * `simulate_heston`    — a Monte-Carlo simulator (full-truncation Euler),
      used to show the discretisation subtleties of a genuine 2-D SDE.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class HestonParams:
    v0: float       # initial variance
    kappa: float    # mean-reversion speed
    theta: float    # long-run variance
    xi: float       # vol of vol
    rho: float      # spot/vol correlation

    def as_array(self):
        return np.array([self.v0, self.kappa, self.theta, self.xi, self.rho])

    @staticmethod
    def from_array(a):
        return HestonParams(*a)

    def feller_ok(self):
        """Feller condition 2*kappa*theta > xi^2 keeps variance > 0."""
        return 2 * self.kappa * self.theta > self.xi**2


# ---------------------------------------------------------------------------
# Semi-analytical pricing via the characteristic function
# ---------------------------------------------------------------------------
# Gauss-Legendre nodes/weights for the integral, computed once.
_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(128)


def _char_func(phi, j, S0, r, T, p: "HestonParams"):
    """
    Heston characteristic function f_j (j = 1, 2), in the stable
    "little trap" form (Albrecher et al. 2007) that avoids the branch-cut
    blow-up of the original 1993 formula at long maturities.
    """
    v0, kappa, theta, xi, rho = p.v0, p.kappa, p.theta, p.xi, p.rho
    u = 0.5 if j == 1 else -0.5
    b = (kappa - rho * xi) if j == 1 else kappa
    x = np.log(S0)

    rsp = rho * xi * phi * 1j
    d = np.sqrt((rsp - b) ** 2 - xi**2 * (2 * u * phi * 1j - phi**2))
    g = (b - rsp - d) / (b - rsp + d)          # reciprocal of the 1993 'g'

    exp_dT = np.exp(-d * T)
    C = (r * phi * 1j * T
         + (kappa * theta / xi**2)
         * ((b - rsp - d) * T - 2.0 * np.log((1.0 - g * exp_dT) / (1.0 - g))))
    D = (b - rsp - d) / xi**2 * (1.0 - exp_dT) / (1.0 - g * exp_dT)

    return np.exp(C + D * v0 + 1j * phi * x)


def _P(j, S0, K, r, T, p: "HestonParams", upper=200.0):
    """In-the-money probability P_j via Gil-Pelaez inversion (Gauss-Legendre)."""
    # map Gauss-Legendre nodes from [-1,1] to [0, upper]
    phi = 0.5 * upper * (_GL_NODES + 1.0)
    w = 0.5 * upper * _GL_WEIGHTS
    f = _char_func(phi, j, S0, r, T, p)
    integrand = np.real(np.exp(-1j * phi * np.log(K)) * f / (1j * phi))
    return 0.5 + integrand @ w / np.pi


def heston_call_price(S0, K, r, T, p: "HestonParams"):
    """Semi-analytical European call price under Heston."""
    P1 = _P(1, S0, K, r, T, p)
    P2 = _P(2, S0, K, r, T, p)
    price = S0 * P1 - K * np.exp(-r * T) * P2
    return max(price, 0.0)


# ---------------------------------------------------------------------------
# Monte-Carlo simulation of the Heston SDE
# ---------------------------------------------------------------------------
def simulate_heston(S0, r, T, p: "HestonParams", n_steps, n_paths,
                    rng=None, return_var=False):
    """
    Simulate Heston with a **full-truncation Euler** scheme.

    Naively discretising the CIR variance can produce *negative* variance,
    after which sqrt(v) is undefined.  Full truncation fixes this by using
    max(v, 0) wherever the variance enters a coefficient — the standard,
    low-bias practical remedy.  This is exactly the kind of scheme choice a
    desk makes when no exact step exists.
    """
    rng = np.random.default_rng() if rng is None else rng
    dt = T / n_steps
    sqrt_dt = np.sqrt(dt)
    v0, kappa, theta, xi, rho = p.v0, p.kappa, p.theta, p.xi, p.rho

    logS = np.full(n_paths, np.log(S0))
    v = np.full(n_paths, v0)

    for _ in range(n_steps):
        z1 = rng.standard_normal(n_paths)
        z2 = rng.standard_normal(n_paths)
        # correlate the two Brownian shocks
        dW_v = sqrt_dt * z1
        dW_S = sqrt_dt * (rho * z1 + np.sqrt(1 - rho**2) * z2)

        v_pos = np.maximum(v, 0.0)
        sqrt_v = np.sqrt(v_pos)
        # log-spot (exact-in-form Euler on log to keep S positive)
        logS += (r - 0.5 * v_pos) * dt + sqrt_v * dW_S
        # full-truncation variance update
        v = v + kappa * (theta - v_pos) * dt + xi * sqrt_v * dW_v

    S_T = np.exp(logS)
    return (S_T, np.maximum(v, 0.0)) if return_var else S_T


def heston_mc_call(S0, K, r, T, p: "HestonParams", n_steps, n_paths, rng=None):
    """Monte-Carlo Heston call price (for cross-checking the semi-analytical formula)."""
    S_T = simulate_heston(S0, r, T, p, n_steps, n_paths, rng=rng)
    disc_payoff = np.exp(-r * T) * np.maximum(S_T - K, 0.0)
    return disc_payoff.mean(), disc_payoff.std(ddof=1) / np.sqrt(n_paths)
