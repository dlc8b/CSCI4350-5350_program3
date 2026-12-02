# main.py

import argparse
import math
from data_utils import read_csv, accuracy, rmse, r2, standardize, purity
from decision_tree import make_tree, predict_tree, print_tree
from linear_regression import recipe, predict, gradient_descent, convert_coefficients
from kmeans import kmeans, elbow


# identifier for file names and column names for each algorithm
TREE_TRAIN = "loan_train.csv"
TREE_TEST = "loan_test.csv"
TREE_TARGET = "approved"
TREE_ID = "applicant_id"

LINREG_TRAIN = "house_train.csv"
LINREG_TEST = "house_test.csv"
LINREG_TARGET = "price_k"
LINREG_ID = None

KMEANS_FILE = "customers.csv"
KMEANS_SEGMENTS = "customers_true_segments.csv"
KMEANS_ID = "customer_no"


def make_drop_list(args, id_column):
    # build the list of columns to leave out, from --drop and --drop-id
    drop_list = []
    if args.drop is not None:
        for name in args.drop.split(","):
            drop_list.append(name.strip())
    if args.drop_id and id_column is not None:
        drop_list.append(id_column)
    return drop_list # if there are none, it returns an empty list


def run_kmeans(args):
    # open file
    rows = read_csv(KMEANS_FILE)
    segment_rows = read_csv(KMEANS_SEGMENTS)
    # match each true segment to its customer using customer_no
    # the customer id is never a feature, so always leave it out
    # build the points and keep the true segments for purity
    # run on the raw data first
    labels, centers, sse = kmeans(points, args.k, args.seed)
    # then on standardized data if asked (empty list because there is no test set) (if args.standardize == True)
    # print sse for k = 1 through 8 if asked (args.elbow)
    
def run_linreg(args):
    # read csv and assign variables
    train_rows = read_csv(LINREG_TRAIN)
    test_rows = read_csv(LINREG_TEST)
    drop_list = make_drop_list(args, LINREG_ID)
    features = get_features(train_rows, LINREG_TARGET, drop_list)
    # build x and y for both sets
    x_train = []
    y_train = []
    # standardize if asked, using only the training numbers (if args.standardize == True)
    train_in = x_train
    if args.standardize:
        train_in, test_in, means, scales = standardize(x_train, x_test)
    # fit the model and locate any errors the algorithms raise
    # convert back so the coefficients work on the original data (if args.standardize == True)
    
def run_tree(args):
    # read csv and assign variables
    train_rows = read_csv(TREE_TRAIN)
    test_rows = read_csv(TREE_TEST)
    drop_list = make_drop_list(args, TREE_ID)
    features = get_features(train_rows, TREE_TARGET, drop_list)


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
        run_tree(args)
        run_linreg(args)
        run_kmeans(args)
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
