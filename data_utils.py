

import csv
import math


def read_csv(path):
    # read a csv file into a list of dictionaries
    with open(path, newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def is_number(value):
    try:
        float(value)
        return True
    except (TypeError, ValueError("value is not applicable")):
        return False


def accuracy(actual, predicted):
    return sum(a == p for a, p in zip(actual, predicted)) / len(actual)


def rmse(actual, predicted):
    return math.sqrt(sum((a-p) ** 2 for a, p in zip(actual, predicted)) / len(actual))


def r2(actual, predicted):
    mean = sum(actual) / len(actual)
    total = sum((v-mean) ** 2 for v in actual)
    return 1 - sum((a-p) ** 2 for a, p in zip(actual, predicted)) / total


def standardize(train, test):
    # standardize each numeric column using training means and deviations
    means = [sum(row[j] for row in train) / len(train) for j in range(len(train[0]))]
    scales = []
    for j, mean in enumerate(means):
        variance = sum((row[j]-mean) ** 2 for row in train) / len(train)
        scales.append(math.sqrt(variance) or 1.0)
    change = lambda rows: [[(v-means[j])/scales[j] for j, v in enumerate(row)] for row in rows]
    return change(train), change(test), means, scales


def purity(labels, truth):
    # count the majority truth label inside each predicted cluster
    total = 0
    for cluster in set(labels):
        group = [t for c, t in zip(labels, truth) if c == cluster]
        total += max(group.count(label) for label in set(group))
    return total / len(labels)
#determine if a list of values is numeric or not
def is_numeric(values):
    if not values:
        return False
    #check if all values in the list can be converted to float, indicating they are numeric
    try:
        for value in values:
            float(value)
        return True
    except (ValueError, TypeError):
        return False
#get the feature types of a dataset, excluding specified columns
def get_feature_types(rows, excluded_columns=None):
    if not rows:
        return {}

    if excluded_columns is None:
        excluded_columns = []
    feature_types = {}
    #loop through each column in the first row of the dataset
    for column in rows[0].keys():

        if column in excluded_columns:
            continue
        #get the values for the current column from all rows
        values = [row[column] for row in rows]
        #determine if the values are numeric or categorical based on the is_numeric function
        if is_numeric(values):
            feature_types[column] = "numeric"
        else:
            feature_types[column] = "categorical"

    return feature_types