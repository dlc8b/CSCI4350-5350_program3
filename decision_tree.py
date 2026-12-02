import math

def entropy(labels):
    # Calculate the entropy of a list of labels.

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


def majority_class(rows,target):
    counts = {}
    for row in rows:
        label = row[target]
        counts[label] = counts.get(label, 0) + 1
    # Return the label with the highest count (majority class) from the counts dictionary
    return sorted(counts, key=lambda x: counts[x], reverse=True)[0]

def best_split(rows, feature, target, criterion, featureTypes):
    bestSplit = None
    bestScore = -1
    bestGain = 0
    #numeric feature
    for f in feature:
        if featureTypes[f] == 'numeric':

            values = sorted(set(row[f] for row in rows))
            for i in range(len(values) - 1):
                threshold = (values[i] + values[i + 1]) / 2
                left = [row for row in rows if row[f] <= threshold]
                right = [row for row in rows if row[f] > threshold]
                groups = [left, right]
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
                    bestSplit = {"feature": f, "type": "numeric", "threshold": threshold, "groups": {"left": left, "right": right}, "score": bestScore, "gain": bestGain}
        #catigorical feature
        else:
            values = sorted(set(row[f] for row in rows))

            groups = []

            for value in values:
                group = [row for row in rows if row[f] == value]
                groups.append(group)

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

        spot = split(rows, feature, target, criterion, featureTypes)
        if spot is None:
            return {"label": majority, "Majority": majority, "count": len(rows)}
        node = {"feature": spot["feature"], "type": spot["type"], "Majority": majority, "count": len(rows), "children": {}}
        if spot["type"] == "numeric":
            node["threshold"] = spot["threshold"]

            node["children"]["left"] = make_tree(spot["groups"]["left"], feature, target, criterion, maxdepth, minsplit, depth + 1, featureTypes)
            node["children"]["right"] = make_tree(spot["groups"]["right"], feature, target, criterion, maxdepth, minsplit, depth + 1, featureTypes)
        else:
            for value, group in spot["groups"].items():
                node["children"][value] = make_tree(group, feature, target, criterion, maxdepth, minsplit, depth + 1, featureTypes)
        return node