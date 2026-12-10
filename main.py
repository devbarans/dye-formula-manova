import argparse
import os

from manova.analysis import run_manova
from manova.dataset import load_groups
from manova.report import render

DEFAULT_DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "dye_formulas.csv")


def main():
    parser = argparse.ArgumentParser(description="One-way MANOVA with Wilks' lambda")
    parser.add_argument("--data", default=DEFAULT_DATA, help="CSV file: group,x1,x2,...")
    parser.add_argument("--alpha", type=float, default=0.05, help="significance level")
    args = parser.parse_args()

    variables, groups = load_groups(args.data)
    result = run_manova(groups, alpha=args.alpha)
    print(render(variables, result))


if __name__ == "__main__":
    main()
