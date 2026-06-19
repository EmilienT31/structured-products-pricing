"""Run all three demos in order and write every figure to ../figures/."""

import importlib
import sys

DEMOS = [
    ("01_discretization_schemes", "Discretisation schemes & convergence"),
    ("02_pricing_methods", "Monte-Carlo vs finite-difference vs analytic"),
    ("03_calibration", "Heston calibration to a mock vol surface"),
]


def main():
    sys.path.insert(0, __import__("os").path.dirname(__file__))
    for module_name, title in DEMOS:
        print(f"\n=== {title} ===")
        mod = importlib.import_module(module_name)
        mod.main()
    print("\nAll done. See the figures/ folder.")


if __name__ == "__main__":
    main()
