"""Binary perceptron from the supplied algorithm, using labels -1 and +1.

Run with: python perceptron.py
"""


def predict(features, weights, bias):
    """Use +1 at score zero so the prediction is always a binary label."""
    score = sum(w * x for w, x in zip(weights, features)) + bias
    return 1 if score >= 0 else -1


def perceptron(X, y, learning_rate=1.0, allowed_error=0, max_epochs=100,
               verbose=False):
    """Return weights, bias, and the number of online mistakes per epoch.

    allowed_error is a count of mistakes, not a percentage.
    X contains feature rows; y contains their corresponding labels.
    """
    if not X or len(X) != len(y):
        raise ValueError("Provide nonempty X and one label per row.")
    if not X[0] or any(len(row) != len(X[0]) for row in X):
        raise ValueError("Feature rows must have the same nonzero length.")
    if any(label not in (-1, 1) for label in y):
        raise ValueError("Labels must be -1 or +1.")
    if learning_rate <= 0 or allowed_error < 0 or max_epochs < 1:
        raise ValueError("Use a positive rate, nonnegative error, and epochs >= 1.")

    weights = [0.0] * len(X[0])  # theta
    bias = 0.0                  # theta_0
    errors = len(X)             # epsilon_D
    epoch = 0                  # T
    history = []

    # Corrected image condition: T < T_a (not T > T_a).
    while errors > allowed_error and epoch < max_epochs:
        epoch += 1
        errors = 0
        if verbose:
            print(f"\nEpoch {epoch}")

        for features, label in zip(X, y):
            score = sum(w * x for w, x in zip(weights, features)) + bias
            prediction = predict(features, weights, bias)
            error = int(prediction != label)  # sign(abs(y - prediction))
            errors += error

            # Since labels are -1/+1, sign(label) equals label.
            bias += learning_rate * label * error
            weights = [
                w + learning_rate * label * x * error
                for w, x in zip(weights, features)
            ]

            if verbose:
                print(f"  x={features}, y={label:+d}, score={score:g}, "
                      f"prediction={prediction:+d}, error={error} "
                      f"-> weights={weights}, bias={bias:g}")

        history.append(errors)
        if verbose:
            print(f"  Mistakes: {errors}")

    return weights, bias, history


def main():
    # AND: only (1, 1) is positive. False is encoded as -1.
    X = [[0, 0], [0, 1], [1, 0], [1, 1]]
    y = [-1, -1, -1, 1]
    weights, bias, history = perceptron(X, y, verbose=True)

    print(f"\nFinal weights: {weights}")
    print(f"Final bias: {bias:g}")
    print(f"Mistakes per epoch: {history}")
    print("\nPredictions on the training data:")
    predictions = [predict(row, weights, bias) for row in X]
    for row, expected, actual in zip(X, y, predictions):
        print(f"  {row}: expected={expected:+d}, predicted={actual:+d}")
    assert predictions == y, "The AND example should be learned correctly."


if __name__ == "__main__":
    main()
