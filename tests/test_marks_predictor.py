"""Tests for the from-scratch linear regression model.

Run from the project folder with:
    python3 -m unittest discover -s tests -v
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from marks_predictor import (  # noqa: E402
    LinearRegression,
    load_dataset,
    mean_absolute_error,
    r2_score,
    solve_linear_system,
    train_test_split,
)

DATA = Path(__file__).parent.parent / "data" / "student_marks.csv"


class TestSolveLinearSystem(unittest.TestCase):
    def test_simple_system(self):
        # 2x + y = 5 ; x + 3y = 10  ->  x = 1, y = 3
        solution = solve_linear_system([[2, 1], [1, 3]], [5, 10])
        self.assertAlmostEqual(solution[0], 1.0)
        self.assertAlmostEqual(solution[1], 3.0)

    def test_singular_system_raises(self):
        with self.assertRaises(ValueError):
            solve_linear_system([[1, 1], [2, 2]], [3, 6])


class TestLinearRegression(unittest.TestCase):
    def test_recovers_a_known_line(self):
        # y = 5 + 2*x1 + 3*x2 exactly, so the model should recover it.
        features = [[0, 0], [1, 0], [0, 1], [1, 1], [2, 3], [4, 1]]
        targets = [5 + 2 * a + 3 * b for a, b in features]
        model = LinearRegression().fit(features, targets)
        self.assertAlmostEqual(model.intercept_, 5.0, places=4)
        self.assertAlmostEqual(model.coefficients_[0], 2.0, places=4)
        self.assertAlmostEqual(model.coefficients_[1], 3.0, places=4)
        self.assertAlmostEqual(model.predict_one([3, 2]), 17.0, places=4)

    def test_predict_before_fit_raises(self):
        with self.assertRaises(RuntimeError):
            LinearRegression().predict_one([1, 2, 3])

    def test_wrong_feature_count_raises(self):
        model = LinearRegression().fit([[1, 2], [2, 3], [3, 4]], [1, 2, 3])
        with self.assertRaises(ValueError):
            model.predict_one([1])


class TestMetrics(unittest.TestCase):
    def test_mae(self):
        self.assertAlmostEqual(mean_absolute_error([10, 20], [12, 18]), 2.0)

    def test_perfect_r2(self):
        self.assertAlmostEqual(r2_score([1, 2, 3], [1, 2, 3]), 1.0)

    def test_mean_prediction_r2_is_zero(self):
        self.assertAlmostEqual(r2_score([1, 2, 3], [2, 2, 2]), 0.0)


class TestDatasetAndSplit(unittest.TestCase):
    def test_sample_dataset_loads(self):
        features, targets = load_dataset(DATA)
        self.assertEqual(len(features), len(targets))
        self.assertGreaterEqual(len(features), 30)
        self.assertTrue(all(len(row) == 3 for row in features))

    def test_split_is_reproducible_and_complete(self):
        features, targets = load_dataset(DATA)
        first = train_test_split(features, targets)
        second = train_test_split(features, targets)
        self.assertEqual(first, second)
        x_train, x_test, y_train, y_test = first
        self.assertEqual(len(x_train) + len(x_test), len(features))
        self.assertEqual(len(y_train) + len(y_test), len(targets))

    def test_model_beats_guessing_the_mean_on_test_data(self):
        features, targets = load_dataset(DATA)
        x_train, x_test, y_train, y_test = train_test_split(features, targets)
        model = LinearRegression().fit(x_train, y_train)
        predictions = model.predict(x_test)
        self.assertGreater(r2_score(y_test, predictions), 0.5)
        self.assertLess(mean_absolute_error(y_test, predictions), 8.0)


if __name__ == "__main__":
    unittest.main()
