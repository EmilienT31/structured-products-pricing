"""
Monte-Carlo pricing.
====================

Risk-neutral pricing says the price of a European option is the discounted
*expected* payoff:

        price = e^{-rT} E[ payoff(S_T) ] .

Monte Carlo estimates that expectation by:
    1. simulating many terminal underlyings S_T (here via the discretised SDE),
    2. averaging the payoffs,
    3. discounting.

It is the *forward* / path-based method — it is how a desk prices exotics whose
payoff depends on the whole path and for which no PDE/closed form is handy.

We also include two staples of a production pricer:
    * a Monte-Carlo **standard error**  (statistical uncertainty ~ 1/sqrt(N)),
    * **antithetic variates**, a variance-reduction trick that prices each
      Brownian path and its mirror image to cancel noise.
"""

from __future__ import annotations

import numpy as np

from .schemes import simulate_gbm, gbm_exact


def _payoff(S_T, K, option):
    if option == "call":
        return np.maximum(S_T - K, 0.0)
    elif option == "put":
        return np.maximum(K - S_T, 0.0)
    raise ValueError("option must be 'call' or 'put'")


def mc_price_exact(S0, K, r, sigma, T, n_paths, option="call",
                   antithetic=True, rng=None):
    """
    Monte-Carlo price using the *exact* GBM step (one giant time step).

    This isolates the **statistical** error of Monte Carlo from any
    **discretisation** error, because the terminal law of S_T is sampled
    without bias.  Useful as the cleanest convergence demo (error ~ 1/sqrt(N)).
    """
    rng = np.random.default_rng() if rng is None else rng
    if antithetic:
        Z = rng.standard_normal(n_paths // 2)
        W_T = np.concatenate([Z, -Z]) * np.sqrt(T)
    else:
        W_T = rng.standard_normal(n_paths) * np.sqrt(T)

    S_T = gbm_exact(S0, r, sigma, T, W_T)  # drift = r under risk-neutral measure
    disc_payoff = np.exp(-r * T) * _payoff(S_T, K, option)

    price = disc_payoff.mean()
    stderr = disc_payoff.std(ddof=1) / np.sqrt(len(disc_payoff))
    return price, stderr


def mc_price_discretised(S0, K, r, sigma, T, n_paths, n_steps,
                         option="call", scheme="euler", rng=None):
    """
    Monte-Carlo price using a *discretised* SDE path (Euler or Milstein).

    This is the realistic setting: for a general model you cannot sample S_T
    exactly, so you step through the SDE.  The resulting price carries BOTH a
    statistical error (finite N) and a discretisation bias (finite n_steps).
    """
    rng = np.random.default_rng() if rng is None else rng
    S_T = simulate_gbm(S0, r, sigma, T, n_steps, n_paths, scheme=scheme, rng=rng)
    disc_payoff = np.exp(-r * T) * _payoff(S_T, K, option)
    price = disc_payoff.mean()
    stderr = disc_payoff.std(ddof=1) / np.sqrt(n_paths)
    return price, stderr
