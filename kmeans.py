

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


def standardize(points):
    # rescale every column so it has mean 0 and standard deviation 1
    n = len(points)
    d = len(points[0])

    # find the mean of each column
    means = []
    for j in range(d):
        total = 0.0
        for p in points:
            total = total + p[j]
        means.append(total / n)

    # find the standard deviation of each column (divide by n)
    stds = []
    for j in range(d):
        total = 0.0
        for p in points:
            total = total + (p[j] - means[j]) ** 2
        std = (total / n) ** 0.5
        # if a column never changes, use 1 so we never divide by zero
        if std == 0:
            std = 1.0
        stds.append(std)

    # build the new standardized points one row at a time
    scaled_points = []
    for p in points:
        new_point = []
        for j in range(d):
            new_point.append((p[j] - means[j]) / stds[j])
        scaled_points.append(new_point)

    return scaled_points, means, stds


def convert_centers_back(centers, means, stds):
    # turn standardized centroids back into the original units
    # this makes the centroids easy to read (dollars, fractions, etc.)
    original_centers = []
    for center in centers:
        new_center = []
        for j in range(len(center)):
            new_center.append(center[j] * stds[j] + means[j])
        original_centers.append(new_center)
    return original_centers


def distance(a, b):
    # squared euclidean distance between two points
    total = 0
    for i in range(len(a)):
        difference = a[i] - b[i]
        total = total + difference * difference
    return total


def pick_starting_centers(points, k, rng):
    # kmeans++ start: pick the first center at random, then pick the rest
    # with a chance that grows with the distance to the closest center

    centers = []

    # the first center is a random point
    first = rng.choice(points)
    centers.append(list(first))

    # keep adding centers until we have k of them
    while len(centers) < k:

        # for each point, find how far it is from its closest center
        weights = []
        for p in points:
            smallest = distance(p, centers[0])
            for c in centers:
                d = distance(p, c)
                if d < smallest:
                    smallest = d
            weights.append(smallest)

        # add up all the weights
        total = 0
        for w in weights:
            total = total + w

        # if every point is already a center, just take the next point
        if total == 0:
            centers.append(list(points[len(centers) % len(points)]))
            continue

        # pick a random spot along the total weight
        pick = rng.random() * total

        # walk through the points until we pass that spot
        chosen = -1
        for i in range(len(points)):
            pick = pick - weights[i]
            if pick <= 0:
                chosen = i
                break

        # rounding can make us miss, so fall back to the last point
        if chosen == -1:
            chosen = len(points) - 1

        centers.append(list(points[chosen]))

    return centers


def assign_points(points, centers):
    # give every point the label of its closest center
    labels = []
    for p in points:
        best_center = 0
        best_distance = distance(p, centers[0])
        for c in range(1, len(centers)):
            d = distance(p, centers[c])
            if d < best_distance:
                best_distance = d
                best_center = c
        labels.append(best_center)
    return labels


def update_centers(points, labels, centers, k):
    # move every center to the average of the points assigned to it
    # if a center has no points, move it to the point that is farthest
    # from its own center (only from clusters that have more than one point)
    # returns the new centers and whether any empty cluster was fixed

    d = len(points[0])

    # count how many points each cluster has
    counts = []
    for c in range(k):
        counts.append(0)
    for label in labels:
        counts[label] = counts[label] + 1

    # calculate the average for each cluster
    new_centers = []
    for c in range(k):
        sums = []
        for j in range(d):
            sums.append(0.0)

        # add up the points that belong to this cluster
        for i in range(len(points)):
            if labels[i] == c:
                for j in range(d):
                    sums[j] = sums[j] + points[i][j]

        if counts[c] > 0:
            # divide by the count to get the average
            average = []
            for j in range(d):
                average.append(sums[j] / counts[c])
            new_centers.append(average)
        else:
            # empty cluster: keep the old center for now, fix it below
            new_centers.append(list(centers[c]))

    # now fix any empty clusters
    repaired = False
    for c in range(k):
        if counts[c] == 0:

            # find the farthest point from its own center
            far_index = -1
            far_distance = -1
            for i in range(len(points)):
                # skip points that are alone in their cluster
                # (taking them would just make another empty cluster)
                if counts[labels[i]] > 1:
                    dist = distance(points[i], new_centers[labels[i]])
                    if dist > far_distance:
                        far_distance = dist
                        far_index = i

            # move the empty cluster onto that point
            if far_index != -1:
                counts[labels[far_index]] = counts[labels[far_index]] - 1
                labels[far_index] = c
                counts[c] = 1
                new_centers[c] = list(points[far_index])
                repaired = True

    return new_centers, repaired


def calculate_sse(points, labels, centers):
    # sum of squared distances from each point to its own center
    total = 0
    for i in range(len(points)):
        total = total + distance(points[i], centers[labels[i]])
    return total


def kmeans_once(points, k, rng, max_iter=300):
    # run kmeans one time from one random start

    # pick the starting centers with kmeans++
    centers = pick_starting_centers(points, k, rng)

    # start with labels of -1 so the first pass always counts as a change
    labels = []
    for i in range(len(points)):
        labels.append(-1)

    # repeat assign and update, up to max_iter times
    for iteration in range(max_iter):

        # assignment step
        new_labels = assign_points(points, centers)
        changed = new_labels != labels
        labels = new_labels

        # update step
        centers, repaired = update_centers(points, labels, centers, k)

        # if an empty cluster was fixed, keep going so things can settle
        if repaired:
            changed = True

        # stop early if nothing changed
        if not changed:
            break

    sse = calculate_sse(points, labels, centers)
    return labels, centers, sse


def kmeans(points, k, seed=4350, n_init=10):
    # run kmeans n_init times and keep the run with the lowest sse
    best = None
    for run in range(n_init):
        # a different seed each run gives a different random start
        rng = random.Random(seed + run)
        result = kmeans_once(points, k, rng)

        # result[2] is the sse
        if best is None or result[2] < best[2]:
            best = result
    return best


def elbow(points, seed=4350):
    # find the sse for k = 1 through 8 so we can look for the elbow
    results = []
    for k in range(1, 9):
        result = kmeans(points, k, seed)
        results.append((k, result[2]))
    return results


def purity(labels, true_segments):
    # to find how well the clusters match the real segments
    # for each cluster, count the most common true segment
    # then add those up and divide by the number of points

    # find the cluster numbers that exist
    cluster_numbers = []
    for label in labels:
        if label not in cluster_numbers:
            cluster_numbers.append(label)

    total_correct = 0
    for c in cluster_numbers:

        # count how many of each true segment are in this cluster
        segment_counts = {}
        for i in range(len(labels)):
            if labels[i] == c:
                segment = true_segments[i]
                if segment in segment_counts:
                    segment_counts[segment] = segment_counts[segment] + 1
                else:
                    segment_counts[segment] = 1

        # the biggest count is the number the cluster got "right"
        biggest = 0
        for segment in segment_counts:
            if segment_counts[segment] > biggest:
                biggest = segment_counts[segment]
        total_correct = total_correct + biggest

    return total_correct / len(labels)