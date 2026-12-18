"""Command-line interface for the student marks predictor.

Examples
--------
Train and evaluate on a held-out test split::

    python3 main.py train

Predict marks for a new student::

    python3 main.py predict --study-hours 6 --previous-score 70 --sleep-hours 7
"""

from __future__ import annotations

import argparse
from pathlib import Path

from marks_predictor import (
    FEATURE_NAMES,
    LinearRegression,
    evaluate,
    load_dataset,
    train_test_split,
)

DEFAULT_DATA = Path(__file__).parent / "data" / "student_marks.csv"


def command_train(args: argparse.Namespace) -> None:
    """Train on part of the data and report metrics on the held-out part."""
    features, targets = load_dataset(args.data)
    x_train, x_test, y_train, y_test = train_test_split(features, targets)

    model = LinearRegression().fit(x_train, y_train)
    train_metrics = evaluate(model, x_train, y_train)
    test_metrics = evaluate(model, x_test, y_test)

    print(f"Dataset: {len(features)} students "
          f"({len(x_train)} train / {len(x_test)} test)")
    print("\nLearned weights")
    print(f"  intercept       : {model.intercept_:.2f}")
    for name, weight in zip(FEATURE_NAMES, model.coefficients_):
        print(f"  {name:<16}: {weight:+.2f} marks per unit")

    print("\nPerformance")
    print(f"  Train MAE: {train_metrics['mae']:.2f} marks   "
          f"R²: {train_metrics['r2']:.3f}")
    print(f"  Test  MAE: {test_metrics['mae']:.2f} marks   "
          f"R²: {test_metrics['r2']:.3f}")

    print("\nSample test predictions (actual -> predicted)")
    for row, actual, predicted in zip(x_test[:5], y_test[:5], model.predict(x_test[:5])):
        print(f"  study={row[0]:.1f}h previous={row[1]:.0f} sleep={row[2]:.1f}h"
              f"   {actual:.0f} -> {predicted:.1f}")


def command_predict(args: argparse.Namespace) -> None:
    """Train on all available data, then predict for one new student."""
    features, targets = load_dataset(args.data)
    model = LinearRegression().fit(features, targets)

    student = [args.study_hours, args.previous_score, args.sleep_hours]
    raw_prediction = model.predict_one(student)
    # Marks cannot go below 0 or above 100, so clip for display.
    prediction = max(0.0, min(100.0, raw_prediction))

    print("Input")
    print(f"  Study hours    : {args.study_hours}")
    print(f"  Previous score : {args.previous_score}")
    print(f"  Sleep hours    : {args.sleep_hours}")
    print(f"\nPredicted marks: {prediction:.1f} / 100")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Predict student marks with linear regression from scratch."
    )
    parser.add_argument(
        "--data", default=str(DEFAULT_DATA),
        help="Path to the CSV dataset (default: data/student_marks.csv)",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("train", help="Train the model and show MAE / R² metrics")

    predict = subparsers.add_parser("predict", help="Predict marks for a new student")
    predict.add_argument("--study-hours", type=float, required=True,
                         help="Hours studied per day, e.g. 6")
    predict.add_argument("--previous-score", type=float, required=True,
                         help="Previous exam score out of 100, e.g. 70")
    predict.add_argument("--sleep-hours", type=float, required=True,
                         help="Average sleep hours per night, e.g. 7")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "train":
        command_train(args)
    elif args.command == "predict":
        command_predict(args)


if __name__ == "__main__":
    main()
