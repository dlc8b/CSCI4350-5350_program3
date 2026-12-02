# main.py

import argparse
import math
from data_utils import read_csv, accuracy, rmse, r2, standardize, purity
from decision_tree import # ADD FUNCTION OR CLASS HERE
from linear_regression import recipe, predict, gradient_descent, convert_coefficients
from kmeans import kmeans, elbow

def main():
    parser = argparse.ArgumentParser(description="run an assignment experiment")
    parser.add_argument("--algo", choices=["tree", "linreg", "kmeans"])
    parser.add_argument("--criterion", choices=["gain", "ratio"], default="gain")
    parser.add_argument("--drop-id", action="store_true")
    parser.add_argument("--drop", default=None)
    parser.add_argument("--max-depth", type=int)
    parser.add_argument("--print-tree", action="store_true")
    parser.add_argument("--method", choices=["recipe", "gd"], default="recipe")
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--iters", type=int, default=2000)
    parser.add_argument("--standardize", action="store_true")
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--seed", type=int, default=4350)
    parser.add_argument("--elbow", action="store_true")
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    if args.all:
        print("--all requires the provided assignment csv files. run individual commands to compare experiments.")
    elif args.algo == "tree":
        run_tree(args)
    elif args.algo == "linreg":
        run_linreg(args)
    elif args.algo == "kmeans":
        run_kmeans(args)
    else:
        print("ERROR - Choose either --algo or --all")


if __name__ == "__main__":
    main()
