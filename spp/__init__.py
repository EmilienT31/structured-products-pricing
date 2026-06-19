"""
spp — Structured Products Pricing (teaching project)
====================================================

A self-contained, *didactic* library showing the two pillars of pricing
structured products on a trading desk:

1. **Model simulation & discretisation** — how stochastic differential
   equations (SDEs) are turned into something a computer can step through
   in time (Euler-Maruyama, Milstein) and how those schemes converge.

2. **Pricing methods** — three independent ways to price the *same*
   vanilla European option so their errors can be compared:
       * closed-form Black-Scholes        (the "truth" for the simple model)
       * Monte-Carlo simulation           (forward, path-based)
       * finite-difference PDE solver     (backward, grid-based)

3. **Calibration** — fitting a model (Heston) to a *mock* implied-volatility
   surface by minimising a root-mean-squared error with optimisation
   algorithms, exactly as you would on a desk before pricing exotics.

Nothing here touches real market data; every number is generated internally
so the focus stays on the *numerical methods*.
"""

from . import black_scholes, schemes, monte_carlo, finite_difference, heston, calibration

__all__ = [
    "black_scholes",
    "schemes",
    "monte_carlo",
    "finite_difference",
    "heston",
    "calibration",
]
