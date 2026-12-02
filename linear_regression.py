

import math

# size_sqm is exactly another measurement of size_sqft, so the all-feature
# recipe has dependent columns and no unique set of slopes. gaussian elimination
# detects the zero pivot and reports the singular system instead of inventing
# coefficients. dropping size_sqm leaves the four independent inputs.
# raw gradient descent mixes square-foot counts with small values such as age.
# this makes the cost surface badly scaled, so a tiny step can still overshoot.
# standardization gives each input a comparable spread, allowing a useful step.
# gradient descent and the centered recipe both minimize the same squared error.
# with independent inputs that quadratic has one minimum, so both methods
# approach the same slopes and intercept when gradient descent converges.


def gaussian_elimination(matrix, values):
    # solve a square system, refusing pivots that are effectively zero.

    # build the augmented matrix by adding each value to the end of its row
    a = []
    for i in range(len(matrix)):
        new_row = list(matrix[i])
        new_row.append(values[i])
        a.append(new_row)

    # n is the number of equations
    n = len(a)

    # go through each column one at a time
    for col in range(n):

        # find the row with the biggest number in this column (from col downward)
        pivot = col
        for r in range(col, n):
            if abs(a[r][col]) > abs(a[pivot][col]):
                pivot = r

        # if the biggest number is basically zero, the system can't be solved
        if abs(a[pivot][col]) < 1e-10:
            print("error - number is too close to zero to be solved")
            return
            

        # swap the pivot row into the current position
        temp = a[col]
        a[col] = a[pivot]
        a[pivot] = temp

        # divide the whole pivot row by the pivot so the pivot becomes 1
        scale = a[col][col]
        new_pivot_row = []
        for v in a[col]:
            new_pivot_row.append(v / scale)
        a[col] = new_pivot_row

        # use the pivot row to make every other row have 0 in this column
        for row in range(n):
            if row != col:
                # remember how much of the pivot row to subtract
                factor = a[row][col]
                new_row = []
                for j in range(n + 1):
                    new_row.append(a[row][j] - factor * a[col][j])
                a[row] = new_row

    # the last column now holds the answers
    answers = []
    for i in range(n):
        answers.append(a[i][-1])
    return answers


def recipe(x, y):
    # n is the number of data points, d is the number of features
    n = len(x)
    d = len(x[0])

    # find the average of each feature column
    means = []
    for j in range(d):
        total = 0
        for row in x:
            total = total + row[j]
        means.append(total / n)

    # find the average of the target values
    y_total = 0
    for value in y:
        y_total = y_total + value
    ymean = y_total / n

    # build the matrix of sums of (feature - mean) products
    sums = []
    for j in range(d):
        sums_row = []
        for k in range(d):
            total = 0
            for r in x:
                total = total + (r[j] - means[j]) * (r[k] - means[k])
            sums_row.append(total)
        sums.append(sums_row)

    # build the right side: sums of (feature - mean) times (target - mean)
    rhs = []
    for j in range(d):
        total = 0
        for i in range(len(x)):
            r = x[i]
            total = total + (r[j] - means[j]) * (y[i] - ymean)
        rhs.append(total)

    # solve the system to get the slopes
    slopes = gaussian_elimination(sums, rhs)

    # calculate the intercept using the means and slopes
    slope_part = 0
    for j in range(d):
        slope_part = slope_part + slopes[j] * means[j]
    intercept = ymean - slope_part

    return slopes, intercept


def predict(x, slopes, intercept):
    # make a prediction for every row of data
    predictions = []
    for row in x:
        total = 0
        # multiply each value by its slope and add it up
        for v, m in zip(row, slopes):
            total = total + v * m
        # add the intercept at the end
        total = total + intercept
        predictions.append(total)
    return predictions


def gradient_descent(x, y, rate=0.1, iterations=2000):
    # start with all weights and the bias at zero
    weights = [0.0] * len(x[0])
    bias = 0.0

    # keep a list of the cost at every step
    history = []

    # repeat the learning step many times
    for _ in range(iterations):

        # find the error for each data point (prediction minus target)
        errors = []
        for i in range(len(y)):
            prediction = 0
            for j in range(len(weights)):
                prediction = prediction + x[i][j] * weights[j]
            prediction = prediction + bias
            errors.append(prediction - y[i])

        # calculate the cost (half the average squared error)
        squared_total = 0
        for e in errors:
            squared_total = squared_total + e * e
        cost = squared_total / (2 * len(y))
        history.append(cost)

        # stop if the cost blew up or is not a normal number
        if not math.isfinite(cost) or cost > 1e100:
            print("error - cost is not a normal number")
            return

        # update each weight by moving it against its gradient
        new_weights = []
        for j in range(len(weights)):
            gradient_total = 0
            for i in range(len(y)):
                gradient_total = gradient_total + errors[i] * x[i][j]
            new_weights.append(weights[j] - rate * gradient_total / len(y))
        weights = new_weights

        # update the bias the same way
        error_total = 0
        for e in errors:
            error_total = error_total + e
        bias = bias - rate * error_total / len(y)

    return weights, bias, history

def convert_coefficients(slopes, intercept, means, scales):
    # turn coefficients learned on standardized data back into original units
    new_slopes = []
    new_intercept = intercept
    for j in range(len(slopes)):
        new_slopes.append(slopes[j] / scales[j])
        new_intercept = new_intercept - slopes[j] * means[j] / scales[j]
    return new_slopes, new_intercept
