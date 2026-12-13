""" ML Model for Iris Flower Classification """

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


FEATURE_COLUMNS = [
    "SepalLengthCm",
    "SepalWidthCm",
    "PetalLengthCm",
    "PetalWidthCm",
]
TARGET_COLUMN = "Species"
DEFAULT_DATA_PATH = Path(r"D:\C DATA\Downloads\Iris.csv")


def load_dataset(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Load and validate the Iris dataset."""
    data = pd.read_csv(path)
    required_columns = set(FEATURE_COLUMNS + [TARGET_COLUMN])
    missing_columns = required_columns.difference(data.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")
    if data[list(required_columns)].isna().any().any():
        raise ValueError("Dataset contains missing values.")

    features = data[FEATURE_COLUMNS]
    target = data[TARGET_COLUMN]
    if target.nunique() != 3:
        raise ValueError(f"Expected 3 species, found {target.nunique()}.")
    return features, target


def build_model() -> Pipeline:
    """Create a reproducible classifier pipeline."""
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(max_iter=1000, random_state=42),
            ),
        ]
    )


def evaluate(path: Path, test_size: float) -> tuple[float, str, str]:
    """Train the model and return its accuracy, report, and confusion matrix."""
    features, target = load_dataset(path)
    train_features, test_features, train_target, test_target = train_test_split(
        features,
        target,
        test_size=test_size,
        random_state=42,
        stratify=target,
    )

    model = build_model()
    model.fit(train_features, train_target)
    predictions = model.predict(test_features)

    labels = sorted(target.unique())
    accuracy = accuracy_score(test_target, predictions)
    report = classification_report(test_target, predictions, labels=labels)
    matrix = confusion_matrix(test_target, predictions, labels=labels)
    matrix_text = (
        "Confusion matrix (rows: actual, columns: predicted)\n"
        f"Labels: {', '.join(labels)}\n"
        f"{matrix}"
    )
    return accuracy, report, matrix_text


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate a logistic regression Iris classifier."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help=f"Path to Iris.csv (default: {DEFAULT_DATA_PATH})",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of rows reserved for testing (default: 0.2)",
    )
    args = parser.parse_args()
    if not 0 < args.test_size < 1:
        parser.error("--test-size must be between 0 and 1")
    return args


def main() -> None:
    args = parse_args()
    accuracy, report, matrix = evaluate(args.data, args.test_size)
    print(f"Test accuracy: {accuracy:.2%}")
    print("\nClassification report:")
    print(report)
    print(matrix)


if __name__ == "__main__":
    main()
