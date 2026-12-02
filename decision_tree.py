import math

def entropy(labels):
    if not labels:
        return 0.0
    counts = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
    results = 0.0

    for count in counts.values():
        p = count / len(labels)
        results -= p * math.log2(p)
    return results

