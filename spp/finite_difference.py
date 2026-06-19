"""
Finite-difference PDE pricing (the theta-scheme).
=================================================

Instead of simulating paths forward (Monte Carlo), we can solve the pricing
*partial* differential equation backward in time.  For Black-Scholes the price
V(S, t) of a European option satisfies

        dV/dt + 1/2 sigma^2 S^2 d2V/dS2 + r S dV/dS - r V = 0,

with the payoff as the terminal condition at t = T.

We lay a grid over (S, t), replace the derivatives by finite differences, and
march from maturity back to today.  The family of schemes is parameterised by
theta:

        theta = 0    -> fully **explicit**   (cheap per step, only conditionally
                                              stable: needs small dt)
        theta = 1    -> fully **implicit**   (unconditionally stable, 1st order
                                              accurate in time)
        theta = 1/2  -> **Crank-Nicolson**   (unconditionally stable, 2nd order
                                              accurate in time — the workhorse)

Working in time-to-maturity  tau = T - t  turns the terminal condition into an
initial condition and the PDE into a forward-in-tau equation we integrate.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import solve_banded


def _terminal_payoff(S_grid, K, option):
    if option == "call":
        return np.maximum(S_grid - K, 0.0)
    return np.maximum(K - S_grid, 0.0)


def fd_price(S0, K, r, sigma, T, option="call", theta=0.5,
             S_max=None, M=200, N=200, return_grid=False):
    """
    Price a European option by the theta finite-difference scheme.

    Parameters
    ----------
    M : number of spatial (asset-price) steps
    N : number of time steps
    theta : 0 explicit, 1 implicit, 0.5 Crank-Nicolson
    S_max : upper bound of the price grid (default ~ a few std devs above spot/strike)

    Returns the price at S0 (linear interpolation onto the grid), or the full
    grid solution if return_grid=True.
    """
    if S_max is None:
        # far enough out that the Dirichlet boundary is effectively exact
        S_max = max(S0, K) * np.exp(3.0 * sigma * np.sqrt(T)) + 1.0

    dS = S_max / M
    dt = T / N
    i = np.arange(M + 1)          # space indices 0..M  (S_i = i*dS)
    S_grid = i * dS

    # --- tridiagonal operator coefficients on interior nodes 1..M-1 ----------
    # The dS cancels because sigma^2 S_i^2 / dS^2 = sigma^2 i^2.
    ii = i[1:-1]
    alpha = 0.5 * dt * (sigma**2 * ii**2 - r * ii)     # multiplies V_{i-1}
    beta = -dt * (sigma**2 * ii**2 + r)                # multiplies V_i
    gamma = 0.5 * dt * (sigma**2 * ii**2 + r * ii)     # multiplies V_{i+1}

    # --- implicit-side matrix A (banded form for solve_banded) ----------------
    # A V^{n+1}_interior = RHS
    n_int = M - 1
    ab = np.zeros((3, n_int))     # rows: super-diag, diag, sub-diag
    ab[0, 1:] = -theta * gamma[:-1]          # super-diagonal
    ab[1, :] = 1.0 - theta * beta            # main diagonal
    ab[2, :-1] = -theta * alpha[1:]          # sub-diagonal

    # --- initial condition (payoff at tau = 0) --------------------------------
    V = _terminal_payoff(S_grid, K, option)

    for n in range(N):
        tau_next = (n + 1) * dt   # time-to-maturity at the new layer

        # Dirichlet boundary values at the new time layer
        if option == "call":
            V0_new = 0.0
            VM_new = S_max - K * np.exp(-r * tau_next)
        else:
            V0_new = K * np.exp(-r * tau_next)
            VM_new = 0.0

        # explicit operator applied to current interior solution
        V_int = V[1:-1]
        expl = (
            (1.0 + (1.0 - theta) * beta) * V_int
            + (1.0 - theta) * alpha * V[:-2]
            + (1.0 - theta) * gamma * V[2:]
        )

        # carry boundary contributions to the RHS
        expl[0] += theta * alpha[0] * V0_new       # implicit boundary, i=1
        expl[-1] += theta * gamma[-1] * VM_new     # implicit boundary, i=M-1

        if theta == 0.0:
            V_new_int = expl                       # explicit: no solve needed
        else:
            V_new_int = solve_banded((1, 1), ab, expl)

        V = np.empty(M + 1)
        V[0], V[-1] = V0_new, VM_new
        V[1:-1] = V_new_int

    if return_grid:
        return S_grid, V
    return float(np.interp(S0, S_grid, V))
