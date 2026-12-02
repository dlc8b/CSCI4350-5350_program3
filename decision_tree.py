import math
from data_utils import get_feature_types #get the feature types of the dataset (numeric or categorical)
#calculate the entropy of a list of labels.
def entropy(labels):
  

    #if the list is empty, return 0.0
    if not labels: 
        return 0.0
    #count the occurrences of each label in the list
    counts = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1

    results = 0.0
    #calculate the entropy using the formula: -sum(p * log2(p)) for each label's probability p
    for count in counts.values():
        p = count / len(labels)
        results -= p * math.log2(p)
    return results


#this fuction calculates the information gain of a split in a decision tree
def information_gain(rows,target,groups):
    #the parent labels are the labels of the original dataset before the split
    parentLabels = [row[target] for row in rows]
    #calculate the entropy of the parent labels
    parentEntropy = entropy(parentLabels)
    total = len(rows)
    #if the total number of rows is 0, return 0.0 to avoid division by zero
    if total == 0:
        return 0.0
    weightedEntropy = 0.0
    #for each group we get the weighted entropy of the group and add it to the total weighted entropy
    for group in groups:
        if not group:
            continue
        labels = [row[target] for row in group]
        weight = len(group) / total
        weightedEntropy += weight * entropy(labels)
    return parentEntropy - weightedEntropy

#split function calculates the weighted entropy of a split in a decision tree
def split(groups):
    #calculate the total number of rows in all groups
    total = sum(len(group) for group in groups)
    if total == 0:
        return 0.0
    
    result = 0.0
    #for each group, calculate the weighted entropy of the group and add it to the total weighted entropy
    for group in groups:
        if not group:
            continue
        weight = len(group) / total
        result += weight * entropy([row[-1] for row in group])
    return result

# Calculate the gain ratio of a split in a decision tree.
def gain_ratio(rows, target, groups):
    # Calculate the information gain of the split
    gain = information_gain(rows, target, groups)
    # Calculate the split information of the split
    splited = split(groups)
    
    # If the split information is 0, return 0.0 to avoid division by zero
    if splited == 0:
        return 0.0
    
    # Return the gain ratio as the information gain divided by the split information
    return gain / splited

#what is the most common label in the dataset, used for majority voting in decision trees
def majority_class(rows,target):
    counts = {}
    for row in rows:
        label = row[target]
        counts[label] = counts.get(label, 0) + 1
    # Return the label with the highest count (majority class) from the counts dictionary
    return sorted(counts, key=lambda x: counts[x], reverse=True)[0]
#the best split function finds the best feature and threshold to split the dataset based on the specified criterion
def best_split(rows, feature, target, criterion, featureTypes):
    bestSplit = None
    bestScore = -1
    bestGain = 0
    #numeric feature
    for f in feature:
        if featureTypes[f] == 'numeric':
            #get the unique values of the feature and sort them
            values = sorted(set(row[f] for row in rows))
            #for all pairs
            for i in range(len(values) - 1):
                #calculate the threshold as the average of two consecutive values
                threshold = (values[i] + values[i + 1]) / 2
                #split the dataset into left and right groups based on the threshold
                left = [row for row in rows if row[f] <= threshold]
                right = [row for row in rows if row[f] > threshold]
                groups = [left, right]
                #calculate the information gain of the split
                gain = information_gain(rows, target, groups)

                if gain <= 0:
                    continue
                if criterion == 'gain':
                    score = gain
                else:
                    score = gain_ratio(rows, target, groups)
                #if the score is better than the best score found so far, update the best split information
                if score > bestScore + 1e-12:
                    bestScore = score   #new line added to store the best score value
                    bestGain = gain #new line added to store the best gain value
                    bestSplit = {"feature": f, "type": "numeric", "threshold": threshold, "groups": {"left": left, "right": right}, "score": bestScore, "gain": bestGain}
        #categorical feature
        else:
            values = sorted(set(row[f] for row in rows))

            groups = []
            #for each unique value of the categorical feature, create a group of rows that have that value
            for value in values:
                group = [row for row in rows if row[f] == value]
                groups.append(group)
            #calculate the information gain of the split
            gain = information_gain(rows, target, groups)
            if gain <= 0:
                continue
            if criterion == 'gain':
                score = gain
            else:
                score = gain_ratio(rows, target, groups)
            if score > bestScore + 1e-12:
                bestScore = score
                bestGain = gain
                bestSplit = {"feature": f, "type": "categorical", "values": values, "groups": groups, "score": bestScore, "gain": bestGain}
    return bestSplit

#builds a decision tree recursively by finding the best split at each node
def make_tree(rows,feature,target,criterion="gain",maxdepth=None,minsplit=2,depth=0,featureTypes=None):
    if featureTypes is None:
        featureTypes = get_feature_types(rows, [target])

    labels = [row[target] for row in rows]

    majority = majority_class(rows, target)
    #pure node, all labels are the same
    if len(set(labels)) == 1:
        return {"class": labels[0], "Majority": majority, "count": len(rows)}
    #max depth reached or not enough samples to split
    if (maxdepth is not None and depth >= maxdepth):
        return {"label": majority, "Majority": majority, "count": len(rows)}
    #too small to split
    if len(rows) < minsplit:
        return {"label": majority, "Majority": majority, "count": len(rows)}
    #this is where we find the best split for the current node
    spot = split(rows, feature, target, criterion, featureTypes)
    if spot is None:
        return {"label": majority, "Majority": majority, "count": len(rows)}
    node = {"feature": spot["feature"], "type": spot["type"], "Majority": majority, "count": len(rows), "children": {}}
    #if the feature is numeric, we create two child nodes for the left and right groups based on the threshold
    if spot["type"] == "numeric":
        node["threshold"] = spot["threshold"]

        node["children"]["left"] = make_tree(spot["groups"]["left"], feature, target, criterion, maxdepth, minsplit, depth + 1, featureTypes)
        node["children"]["right"] = make_tree(spot["groups"]["right"], feature, target, criterion, maxdepth, minsplit, depth + 1, featureTypes)
    #if the feature is categorical, we create a child node for each value in the feature and recursively call make_tree on each group
    else:
        for value, group in spot["groups"].items():
            node["children"][value] = make_tree(group, feature, target, criterion, maxdepth, minsplit, depth + 1, featureTypes)
    return node
#predict the label for a single row using the decision tree
def predict_tree(tree, row):
    #if the tree is a leaf node, return the label of the leaf
    if "label" in tree:
        return tree["label"]
    feature = tree["feature"]

    value = row[feature]
    #if the feature is numeric, we compare the value to the threshold and traverse the left or right child accordingly
    if tree["type"] == "numeric":
        if value <= tree["threshold"]:
            return predict_tree(tree["children"]["left"], row)
        else:
            return predict_tree(tree["children"]["right"], row)
    else:
        #if the feature is categorical, we check if the value exists in the children and traverse accordingly
        if value not in tree["children"]:
            return tree["Majority"]
        child = tree["children"][value]
        return predict_tree(child, row)
#predict the labels for a list of rows using the decision tree
def predict(tree, rows):
    return [predict_tree(tree, row) for row in rows]
#print the decision tree in a readable format
def print_tree(tree, depth=0):
    indent = "  " * depth

    #leaf nodes
    if "label" in tree:
        print(f"{indent}Leaf: {tree['label']} (Majority: {tree['Majority']}, Count: {tree['count']})")
        return
    feature = tree["feature"]
    if tree["type"] == "numeric":
        threshold = tree["threshold"]
        print(f"{indent}{feature} <= {threshold:g}:")
        print_tree(tree["children"]["left"], depth + 1)
        print(f"{indent}{feature} > {threshold:g}:")
        print_tree(tree["children"]["right"], depth + 1)
    else:
        for value, child in tree["children"].items():
            print(f"{indent}{feature} == {value}:")
            print_tree(child, depth + 1)
#count the number of nodes in the decision tree
def count_nodes(tree):
    if "label" in tree:
        return 1
    count = 0
    for child in tree["children"].values():
        count += count_nodes(child)
    return count
