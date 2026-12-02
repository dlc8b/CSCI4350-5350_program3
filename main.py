# main.py

import argparse
import math
from pathlib import Path
from data_utils import read_csv, accuracy, rmse, r2, standardize, purity
from decision_tree import make_tree, predict_tree, print_tree, count_nodes
from linear_regression import recipe, predict, gradient_descent, convert_coefficients
from kmeans import kmeans, elbow


# identifier for file names and column names for each algorithm

#cant find data folder just by path, so use this to get the path to the data folder relative to this file
DATA_DIR = Path(__file__).resolve().parent / "data"

TREE_TRAIN = DATA_DIR / "loan_train.csv"
TREE_TEST = DATA_DIR / "loan_test.csv"
TREE_TARGET = "approved"
TREE_ID = "applicant_id"

LINREG_TRAIN = DATA_DIR / "house_train.csv"
LINREG_TEST = DATA_DIR / "house_test.csv"
LINREG_TARGET = "price_k"
LINREG_ID = None

KMEANS_FILE = DATA_DIR / "customers.csv"
KMEANS_SEGMENTS = DATA_DIR / "customers_true_segments.csv"
KMEANS_ID = "customer_no"


def make_drop_list(args, id_column):
    # build the list of columns to leave out, from --drop and --drop-id
    dropList = []
    if args.drop is not None:
        for name in args.drop.split(","):
            dropList.append(name.strip())
    if args.drop_id and id_column is not None:
        dropList.append(id_column)
    return dropList # if there are none, it returns an empty list
def get_features(rows, target, drop_list):
    # get the list of features from the first row of the dataset, excluding the target and any columns in drop_list
    features = []
    for column in rows[0].keys():
        if column != target and column not in drop_list:
            features.append(column)
    return features

def run_tree_experiment(train_rows, test_rows, criterion="gain", drop_id=False, max_depth=None, show_tree=False):

    #determine which columns should be excluded
    dropList = []

    if drop_id:
        dropList.append(TREE_ID)

    #get the feature columns
    features = get_features(train_rows,TREE_TARGET,dropList)

    #build the decision tree
    tree = make_tree(train_rows,features, TREE_TARGET,criterion,max_depth)

    #get the actual answers
    trainActual = [row[TREE_TARGET]for row in train_rows]
    testActual = [row[TREE_TARGET]for row in test_rows]

    #generate predictions
    trainPredictions = [predict_tree(tree, row)for row in train_rows]
    testPredictions = [predict_tree(tree, row)for row in test_rows]

    #calculate accuracy
    trainAccuracy = accuracy(trainActual,trainPredictions)
    testAccuracy = accuracy(testActual,testPredictions)

    #count the tree nodes
    nodes = count_nodes(tree)

    #print results
    print(f"\nCriterion: {criterion}")
    print(f"Features: {features}")
    print(f"Maximum depth: {max_depth}")
    print(f"Training accuracy: {trainAccuracy *100:.1f}%")
    print(f"Testing accuracy: {testAccuracy *100:.1f}%")
    print(f"Tree nodes: {nodes}")

    # Print the tree if requested
    if show_tree:
        print("\nDecision Tree:")
        print_tree(tree)

    return {
        "train_accuracy": trainAccuracy,
        "test_accuracy": testAccuracy,
        "nodes": nodes,
        "tree": tree
    }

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
    dropList = make_drop_list(args, LINREG_ID)
    features = get_features(train_rows, LINREG_TARGET, dropList)
    # build x and y for both sets
    x_train = []
    y_train = []
    # standardize if asked, using only the training numbers (if args.standardize == True)
    train_in = x_train
    if args.standardize:
        train_in, test_in, means, scales = standardize(x_train, x_test)
    # fit the model and locate any errors the algorithms raise
    # convert back so the coefficients work on the original data (if args.standardize == True)

#run the model on the training and testing data, and calculate RMSE and R^2 for both sets
def run_tree(args):
    #read the training and testing data
    trainRows = read_csv(TREE_TRAIN)
    testRows = read_csv(TREE_TEST)

    #run all four required decision tree experiments
    if args.all:
        print("DECISION TREE EXPERIMENTS")
        experiments = [
            {
                "name": "T1 - Information Gain, All Features",
                "criterion": "gain",
                "drop_id": False,
                "max_depth": None
            },
            {
                "name": "T2 - Information Gain, ID Dropped",
                "criterion": "gain",
                "drop_id": True,
                "max_depth": None
            },
            {
                "name": "T3 - Gain Ratio, All Features",
                "criterion": "ratio",
                "drop_id": False,
                "max_depth": None
            },
            {
                "name": "T4 - Information Gain, ID Dropped, Depth 3",
                "criterion": "gain",
                "drop_id": True,
                "max_depth": 3
            }
        ]
        #run each experiment and print the results
        for experiment in experiments:

            print(experiment["name:"])
            print()

            run_tree_experiment(trainRows, testRows, criterion=experiment["criterion"], drop_id=experiment["drop_id"], max_depth=experiment["max_depth"], show_tree=args.print_tree)

    else:

        #run one experiment using command-line arguments
        dropList = make_drop_list(args, TREE_ID)
        features = get_features(trainRows,TREE_TARGET,dropList)
        tree = make_tree(trainRows,features,TREE_TARGET,args.criterion,args.max_depth)

        #actual answers
        trainActual = [row[TREE_TARGET]for row in trainRows]

        testActual = [row[TREE_TARGET]for row in testRows]

        #prediction test and train 
        trainPredictions = [predict_tree(tree, row)for row in trainRows]
        testPredictions = [predict_tree(tree, row)for row in testRows]

        #accuracy test and train
        trainAccuracy = accuracy(trainActual,trainPredictions)
        testAccuracy = accuracy(testActual,testPredictions)

        #results
        print()
        print("Tree Results")
        print()

        print(f"Criterion: {args.criterion}")
        print(f"Features: {features}")
        print(f"Maximum depth: {args.max_depth}")

        print(f"Training accuracy: {trainAccuracy *100:.1f}%")
        print(f"Testing accuracy: {testAccuracy *100:.1f}%")

        print(f"Tree nodes: {count_nodes(tree)}")

        if args.print_tree:
            print("\nDecision Tree:")
            print_tree(tree)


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
