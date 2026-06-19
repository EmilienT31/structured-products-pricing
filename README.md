# Structured Products Pricing — a teaching project

A small, self-contained Python project that walks through the **numerical
methods behind pricing structured products** on a trading desk. It uses only
mock/synthetic data — the point is to understand the *methods*, not to touch a
real market feed.

The desk workflow it mirrors has two stages:

1. **Calibration** — pick a model and fit its parameters to the options
   implied-volatility surface by minimising a root-mean-squared error with an
   optimisation algorithm.
2. **Pricing** — once calibrated, price options by simulating the model's
   stochastic differential equation (Monte Carlo) or by solving the associated
   PDE (finite differences).

## What's inside

| Topic | Module | What it teaches |
|---|---|---|
| Closed-form reference | `spp/black_scholes.py` | Exact Black–Scholes prices, vega, and implied-vol inversion (Brent root-finding). The "truth" we benchmark against. |
| **Discretisation schemes** | `spp/schemes.py` | How an SDE is stepped through time: **Euler–Maruyama** (strong order ½) vs **Milstein** (strong order 1), with a measurable convergence study on GBM. |
| **Monte-Carlo pricing** | `spp/monte_carlo.py` | Forward, path-based pricing as a discounted expected payoff; statistical error ~ 1/√N; antithetic variance reduction. |
| **Finite-difference pricing** | `spp/finite_difference.py` | Backward PDE solving with the θ-scheme: **explicit** (θ=0), **implicit** (θ=1), **Crank–Nicolson** (θ=½), via a banded linear solve. |
| Stochastic-vol model | `spp/heston.py` | Heston model: semi-analytical price through its characteristic function (fast, for calibration) + a full-truncation Euler Monte-Carlo simulator. |
| **Calibration** | `spp/calibration.py` | Build a mock Heston vol surface, then recover the parameters by minimising implied-vol RMSE with `least_squares` (local LM/TRF) and `differential_evolution` (global). |

## The three figures

Running the scripts writes PNGs to `figures/`:

- `01_discretization_schemes.png` — a sample path (Euler vs Milstein vs exact) and the **log-log strong-convergence plot** whose slopes recover the theoretical orders 0.5 and 1.0.
- `02_pricing_methods.png` — **Monte-Carlo error vs #paths**, **finite-difference error vs grid size** for the three θ-schemes, and a bar chart confirming all three methods agree with the analytic price.
- `03_calibration.png` — market vs fitted smiles, a fit-error heatmap, recovered-vs-true parameters, and the optimiser's RMSE convergence.

## Setup (conda)

```bash
cd ~/Desktop/structured-products-pricing
conda env create -f environment.yml      # creates the 'spp' env and pip-installs the package (editable)
conda activate spp
```

## Run

```bash
python scripts/run_all.py                 # produces all three figures
# or individually:
python scripts/01_discretization_schemes.py
python scripts/02_pricing_methods.py
python scripts/03_calibration.py

pytest -q                                 # cross-checks that the pricers agree
```

## Suggested reading order

1. `spp/schemes.py` — how a continuous SDE becomes a discrete recursion, and why the scheme matters.
2. `scripts/01_*` — *see* the convergence orders.
3. `spp/monte_carlo.py` + `spp/finite_difference.py` and `scripts/02_*` — two independent pricers, two different error sources.
4. `spp/heston.py` + `spp/calibration.py` and `scripts/03_*` — the full "fit a model to the surface" loop.

Numerical-methods background reference (linked by the user):
<https://github.com/cjekel/Introduction-to-Python-Numerical-Analysis-for-Engineers-and-Scientist>
