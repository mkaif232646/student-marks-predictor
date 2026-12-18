"""Multiple linear regression implemented from scratch.

The model predicts a student's marks from three features:

* ``study_hours``    -- hours studied per day
* ``previous_score`` -- marks in the previous exam (out of 100)
* ``sleep_hours``    -- average hours of sleep per night

Only the Python standard library is used.  The weights are found with the
*normal equation* method: for a design matrix ``X`` (with a leading column
of 1s for the intercept) and target vector ``y``, the best-fitting weights
``w`` satisfy ``(X^T X) w = X^T y``.  That small linear system is solved
with Gaussian elimination, which is also written by hand below so every
step can be explained without hiding behind a library call.
"""

from __future__ import annotations

import csv
import random
from pathlib import Path

FEATURE_NAMES = ("study_hours", "previous_score", "sleep_hours")
TARGET_NAME = "marks"


def load_dataset(csv_path: str | Path) -> tuple[list[list[float]], list[float]]:
    """Load features ``X`` and targets ``y`` from a CSV file.

    The CSV must have a header row containing the three feature columns
    and the ``marks`` column.
    """
    features: list[list[float]] = []
    targets: list[float] = []

    with open(csv_path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        expected = set(FEATURE_NAMES) | {TARGET_NAME}
        if reader.fieldnames is None or not expected.issubset(reader.fieldnames):
            raise ValueError(
                f"CSV must contain columns: {', '.join(sorted(expected))}"
            )
        for row in reader:
            features.append([float(row[name]) for name in FEATURE_NAMES])
            targets.append(float(row[TARGET_NAME]))

    if not features:
        raise ValueError("Dataset is empty.")
    return features, targets


def train_test_split(
    features: list[list[float]],
    targets: list[float],
    test_ratio: float = 0.25,
    seed: int = 42,
) -> tuple[list[list[float]], list[list[float]], list[float], list[float]]:
    """Shuffle the data (with a fixed seed) and split it into train/test.

    A fixed seed makes the split reproducible: every run reports the same
    metrics, which is helpful while learning and debugging.
    """
    if not 0 < test_ratio < 1:
        raise ValueError("test_ratio must be between 0 and 1.")
    if len(features) != len(targets):
        raise ValueError("features and targets must have the same length.")

    indices = list(range(len(features)))
    random.Random(seed).shuffle(indices)
    test_size = max(1, round(len(indices) * test_ratio))
    test_idx, train_idx = indices[:test_size], indices[test_size:]

    x_train = [features[i] for i in train_idx]
    x_test = [features[i] for i in test_idx]
    y_train = [targets[i] for i in train_idx]
    y_test = [targets[i] for i in test_idx]
    return x_train, x_test, y_train, y_test


def solve_linear_system(matrix: list[list[float]], vector: list[float]) -> list[float]:
    """Solve ``matrix @ solution = vector`` using Gaussian elimination.

    Partial pivoting (swapping in the largest available pivot) keeps the
    arithmetic numerically stable for the small systems used here.
    """
    size = len(vector)
    # Build an augmented matrix [A | b] so row operations act on both sides.
    rows = [list(matrix[i]) + [vector[i]] for i in range(size)]

    for column in range(size):
        pivot = max(range(column, size), key=lambda r: abs(rows[r][column]))
        if abs(rows[pivot][column]) < 1e-12:
            raise ValueError("Matrix is singular; cannot solve the system.")
        rows[column], rows[pivot] = rows[pivot], rows[column]

        pivot_value = rows[column][column]
        for r in range(column + 1, size):
            factor = rows[r][column] / pivot_value
            for c in range(column, size + 1):
                rows[r][c] -= factor * rows[column][c]

    # Back-substitution: the matrix is now upper-triangular.
    solution = [0.0] * size
    for i in range(size - 1, -1, -1):
        known = sum(rows[i][j] * solution[j] for j in range(i + 1, size))
        solution[i] = (rows[i][size] - known) / rows[i][i]
    return solution


class LinearRegression:
    """A tiny multiple-linear-regression model.

    After :meth:`fit`, ``intercept_`` and ``coefficients_`` hold the learned
    weights.  For example, a coefficient of about 4 for ``study_hours``
    means "one extra study hour is associated with roughly 4 more marks,
    holding the other features fixed" -- an association in this sample
    data, not proof of cause and effect.
    """

    def __init__(self, ridge: float = 1e-6) -> None:
        # A tiny ridge term keeps X^T X invertible even if features are
        # strongly correlated, without noticeably changing the fit.
        self.ridge = ridge
        self.intercept_: float | None = None
        self.coefficients_: list[float] | None = None

    def fit(self, features: list[list[float]], targets: list[float]) -> "LinearRegression":
        """Learn the weights from training data using the normal equation."""
        if not features:
            raise ValueError("Cannot fit on an empty dataset.")
        n_features = len(features[0])
        if any(len(row) != n_features for row in features):
            raise ValueError("All rows must have the same number of features.")
        if len(features) != len(targets):
            raise ValueError("features and targets must have the same length.")

        # Design matrix: prepend 1.0 to each row for the intercept term.
        design = [[1.0, *row] for row in features]
        size = n_features + 1

        # Compute A = X^T X and b = X^T y.
        matrix = [[0.0] * size for _ in range(size)]
        vector = [0.0] * size
        for row, target in zip(design, targets):
            for i in range(size):
                vector[i] += row[i] * target
                for j in range(size):
                    matrix[i][j] += row[i] * row[j]
        for i in range(1, size):  # do not regularise the intercept
            matrix[i][i] += self.ridge

        weights = solve_linear_system(matrix, vector)
        self.intercept_ = weights[0]
        self.coefficients_ = weights[1:]
        return self

    def predict_one(self, features: list[float]) -> float:
        """Predict marks for a single student."""
        if self.intercept_ is None or self.coefficients_ is None:
            raise RuntimeError("Model has not been fitted yet.")
        if len(features) != len(self.coefficients_):
            raise ValueError(
                f"Expected {len(self.coefficients_)} features, got {len(features)}."
            )
        return self.intercept_ + sum(
            weight * value for weight, value in zip(self.coefficients_, features)
        )

    def predict(self, features: list[list[float]]) -> list[float]:
        """Predict marks for several students."""
        return [self.predict_one(row) for row in features]


def mean_absolute_error(actual: list[float], predicted: list[float]) -> float:
    """Average absolute difference between actual and predicted marks."""
    if len(actual) != len(predicted) or not actual:
        raise ValueError("actual and predicted must be non-empty and equal length.")
    return sum(abs(a - p) for a, p in zip(actual, predicted)) / len(actual)


def r2_score(actual: list[float], predicted: list[float]) -> float:
    """R² score: 1.0 is perfect, 0.0 means 'as good as predicting the mean'."""
    if len(actual) != len(predicted) or not actual:
        raise ValueError("actual and predicted must be non-empty and equal length.")
    mean_actual = sum(actual) / len(actual)
    ss_residual = sum((a - p) ** 2 for a, p in zip(actual, predicted))
    ss_total = sum((a - mean_actual) ** 2 for a in actual)
    if ss_total == 0:
        return 1.0 if ss_residual == 0 else 0.0
    return 1.0 - ss_residual / ss_total


def evaluate(
    model: LinearRegression,
    features: list[list[float]],
    targets: list[float],
) -> dict[str, float]:
    """Return MAE and R² for a fitted model on the given data."""
    predictions = model.predict(features)
    return {
        "mae": mean_absolute_error(targets, predictions),
        "r2": r2_score(targets, predictions),
    }
