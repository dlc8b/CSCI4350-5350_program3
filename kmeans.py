

import random

# raw annual_spend numbers are in thousands of dollars, while online_frac is
# between zero and one, so spend dominates raw euclidean distance and purity.
# after standardization all four columns have equal variance and the expected
# four clusters recover the four segments. converted centroids show online_frac
# is nearly constant, so that feature carries almost no segment information.
# for one standardized cluster the squared-error sum equals n times d: for
# each feature the centered squared deviations sum to n because the assignment
# centroid is the mean and population standard deviation is one. there are
# 300 customers and four features, giving 1200.


def distance(a, b):
    return sum((x-y)**2 for x, y in zip(a, b))


def kmeans_once(points, k, rng, max_iter=300):
    centers = [list(rng.choice(points))]
    while len(centers) < k:
        weights = [min(distance(p, c) for c in centers) for p in points]
        total = sum(weights)
        if total == 0:
            centers.append(list(points[len(centers) % len(points)]))
            continue
        pick = rng.random()*total
        for point, weight in zip(points, weights):
            pick -= weight
            if pick <= 0:
                centers.append(list(point))
                break
    labels = [-1]*len(points)
    for _ in range(max_iter):
        new_labels = [min(range(k), key=lambda c: distance(p, centers[c])) for p in points]
        changed = new_labels != labels
        labels = new_labels
        groups = [[p for p, label in zip(points, labels) if label == c] for c in range(k)]
        for c, group in enumerate(groups):
            if group:
                centers[c] = [sum(p[j] for p in group)/len(group) for j in range(len(points[0]))]
            else:
                far = max(range(len(points)), key=lambda i: distance(points[i], centers[labels[i]]))
                centers[c] = list(points[far])
        if not changed:
            break
    sse = sum(distance(p, centers[label]) for p, label in zip(points, labels))
    return labels, centers, sse


def kmeans(points, k, seed=4350, n_init=10):
    best = None
    for run in range(n_init):
        result = kmeans_once(points, k, random.Random(seed+run))
        if best is None or result[2] < best[2]:
            best = result
    return best


def elbow(points, seed=4350):
    return [(k, kmeans(points, k, seed)[2]) for k in range(1, 9)]
