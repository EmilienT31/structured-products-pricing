"""
Cross-checks that the three pricers agree and the calibrator recovers truth.
Run with:  pytest -q
"""

import numpy as np

from spp.black_scholes import bs_price, implied_vol
from spp.monte_carlo import mc_price_exact, mc_price_discretised
from spp.finite_difference import fd_price
from spp.heston import HestonParams, heston_call_price, heston_mc_call
from spp.calibration import make_mock_surface, calibrate_least_squares, rmse

S0, K, r, sigma, T = 100.0, 100.0, 0.02, 0.20, 1.0


def test_implied_vol_roundtrip():
    price = bs_price(S0, K, r, sigma, T, "call")
    assert abs(implied_vol(price, S0, K, r, T, "call") - sigma) < 1e-6


def test_monte_carlo_matches_bs():
    exact = bs_price(S0, K, r, sigma, T, "call")
    rng = np.random.default_rng(0)
    price, se = mc_price_exact(S0, K, r, sigma, T, 400000, antithetic=True, rng=rng)
    assert abs(price - exact) < 5 * se + 1e-3


def test_discretised_mc_close():
    exact = bs_price(S0, K, r, sigma, T, "call")
    rng = np.random.default_rng(0)
    price, se = mc_price_discretised(S0, K, r, sigma, T, 200000, 200,
                                     scheme="milstein", rng=rng)
    assert abs(price - exact) < 0.1


def test_finite_difference_matches_bs():
    exact = bs_price(S0, K, r, sigma, T, "call")
    for theta in (1.0, 0.5):
        price = fd_price(S0, K, r, sigma, T, "call", theta=theta, M=300, N=300)
        assert abs(price - exact) < 0.05


def test_heston_mc_matches_semianalytic():
    p = HestonParams(v0=0.04, kappa=1.5, theta=0.05, xi=0.3, rho=-0.6)
    ana = heston_call_price(S0, K, r, T, p)
    rng = np.random.default_rng(0)
    mc, se = heston_mc_call(S0, K, r, T, p, 200, 200000, rng=rng)
    assert abs(mc - ana) < 5 * se + 0.05


def test_calibration_recovers_params():
    true_p = HestonParams(v0=0.04, kappa=1.5, theta=0.05, xi=0.4, rho=-0.6)
    surf = make_mock_surface(true_params=true_p, noise_bps=0.0, seed=1)
    p_hat, _ = calibrate_least_squares(surf)
    assert rmse(p_hat.as_array(), surf) < 1e-3
