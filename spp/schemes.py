r"""
Discretisation schemes for SDEs.
================================

A generic 1-D Ito SDE looks like

        dX_t = a(X_t, t) dt + b(X_t, t) dW_t
               \_______/      \_______/
                 drift          diffusion

A computer cannot take an infinitesimal `dt`, so we chop [0, T] into N steps
of size `dt = T/N` and advance X from one grid point to the next using an
*approximation* of the SDE.  Two classic schemes:

Euler-Maruyama (order 0.5 strong / 1.0 weak)
--------------------------------------------
        X_{n+1} = X_n + a(X_n) dt + b(X_n) dW_n

    The most direct translation of the SDE: replace dt -> dt and dW -> a normal
    increment  dW_n ~ Normal(0, dt).  Simple, but its *strong* error
    (pathwise) only shrinks like sqrt(dt).

Milstein (order 1.0 strong)
---------------------------
        X_{n+1} = X_n + a dt + b dW_n + 1/2 b b' ( dW_n^2 - dt )

    Adds the next term of the Ito-Taylor expansion, using the derivative b' of
    the diffusion coefficient.  This extra correction halves the order of the
    strong error, so paths converge to the true solution much faster.

We demonstrate both on geometric Brownian motion (GBM)

        dS = mu S dt + sigma S dW ,

whose drift is a(S)=mu*S and diffusion b(S)=sigma*S, so b'(S)=sigma.  GBM is
chosen because it has an *exact* solution
        S_T = S_0 exp[(mu - sigma^2/2) T + sigma W_T],
which lets us measure the discretisation error precisely.
"""

from __future__ import annotations

import numpy as np


def gbm_exact(S0, mu, sigma, T, W_T):
    """Exact GBM solution given the terminal Brownian value W_T."""
    return S0 * np.exp((mu - 0.5 * sigma**2) * T + sigma * W_T)


def simulate_gbm(S0, mu, sigma, T, n_steps, n_paths, scheme="euler",
                 rng=None, return_path=False):
    """
    Simulate GBM with a chosen discretisation scheme.

    The *same* Brownian increments are used regardless of scheme so that the
    error comparison is apples-to-apples.  Returns the terminal values
    (n_paths,) and, optionally, the full path array (n_paths, n_steps+1).
    """
    rng = np.random.default_rng() if rng is None else rng
    dt = T / n_steps
    sqrt_dt = np.sqrt(dt)

    S = np.full(n_paths, float(S0))
    if return_path:
        path = np.empty((n_paths, n_steps + 1))
        path[:, 0] = S

    for n in range(n_steps):
        dW = rng.standard_normal(n_paths) * sqrt_dt
        drift = mu * S * dt
        diffusion = sigma * S * dW
        if scheme == "euler":
            S = S + drift + diffusion
        elif scheme == "milstein":
            # b = sigma*S  ->  b' = sigma  ->  0.5*b*b' = 0.5*sigma^2*S
            S = S + drift + diffusion + 0.5 * sigma**2 * S * (dW**2 - dt)
        else:
            raise ValueError("scheme must be 'euler' or 'milstein'")
        if return_path:
            path[:, n + 1] = S

    return (S, path) if return_path else S


def strong_error(S0, mu, sigma, T, n_steps, n_paths, scheme, rng=None):
    """
    Strong (pathwise) error  E[ |X_N^approx - X_T^exact| ].

    Driven by a shared Brownian path so the approximate and exact terminal
    values correspond to the *same* realisation of randomness.  This is the
    error that distinguishes Euler (~sqrt(dt)) from Milstein (~dt).
    """
    rng = np.random.default_rng() if rng is None else rng
    dt = T / n_steps
    sqrt_dt = np.sqrt(dt)

    S = np.full(n_paths, float(S0))
    W_T = np.zeros(n_paths)
    for _ in range(n_steps):
        dW = rng.standard_normal(n_paths) * sqrt_dt
        W_T += dW
        drift = mu * S * dt
        diffusion = sigma * S * dW
        if scheme == "euler":
            S = S + drift + diffusion
        else:  # milstein
            S = S + drift + diffusion + 0.5 * sigma**2 * S * (dW**2 - dt)

    S_exact = gbm_exact(S0, mu, sigma, T, W_T)
    return np.mean(np.abs(S - S_exact))
