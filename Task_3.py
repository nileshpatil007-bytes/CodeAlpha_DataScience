"""Predict used-car selling prices from the supplied car data."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


DEFAULT_DATA_PATH = Path(r"D:\C DATA\Downloads\car data.csv")
DEFAULT_OUTPUT_DIR = Path("car_price_output")
TARGET_COLUMN = "Selling_Price"
REQUIRED_COLUMNS = {
    "Car_Name",
    "Year",
    "Present_Price",
    "Driven_kms",
    "Fuel_Type",
    "Selling_type",
    "Transmission",
    "Owner",
    TARGET_COLUMN,
}
CATEGORICAL_COLUMNS = ["Car_Name", "Fuel_Type", "Selling_type", "Transmission"]
NUMERIC_COLUMNS = ["Present_Price", "Driven_kms", "Owner", "Car_Age"]


def load_dataset(path: Path, reference_year: int) -> pd.DataFrame:
    """Load, clean, and add vehicle age to the car dataset."""
    data = pd.read_csv(path)
    data.columns = data.columns.astype(str).str.strip()
    missing_columns = REQUIRED_COLUMNS.difference(data.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    data = data.dropna(how="all").copy()
    numeric_columns = [
        "Year",
        "Present_Price",
        "Driven_kms",
        "Owner",
        TARGET_COLUMN,
    ]
    for column in numeric_columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    for column in CATEGORICAL_COLUMNS:
        data[column] = data[column].astype("string").str.strip()
        data[column] = data[column].replace("", pd.NA)

    data = data.dropna(subset=numeric_columns + CATEGORICAL_COLUMNS).copy()
    data["Car_Age"] = reference_year - data["Year"]
    data = data.loc[data["Car_Age"] >= 0]
    if data.empty:
        raise ValueError("No valid car observations remain after cleaning.")
    return data.reset_index(drop=True)


def build_model() -> Pipeline:
    """Create a regression pipeline that encodes categorical features."""
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_COLUMNS,
            ),
            ("numeric", "passthrough", NUMERIC_COLUMNS),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=300,
                    min_samples_leaf=2,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def train_and_evaluate(
    data: pd.DataFrame, test_size: float
) -> tuple[Pipeline, pd.Series, pd.Series, pd.DataFrame]:
    """Train on a random split and return predictions and evaluation metrics."""
    features = data[CATEGORICAL_COLUMNS + NUMERIC_COLUMNS]
    target = data[TARGET_COLUMN]
    train_features, test_features, train_target, test_target = train_test_split(
        features,
        target,
        test_size=test_size,
        random_state=42,
    )

    model = build_model()
    model.fit(train_features, train_target)
    predictions = pd.Series(
        model.predict(test_features),
        index=test_features.index,
        name="Predicted_Price",
    )
    results = pd.DataFrame(
        {
            "Actual_Price": test_target,
            "Predicted_Price": predictions,
        }
    )
    results["Absolute_Error"] = (
        results["Actual_Price"] - results["Predicted_Price"]
    ).abs()
    return model, test_target, predictions, results


def save_charts(
    model: Pipeline,
    actual: pd.Series,
    predicted: pd.Series,
    output_dir: Path,
) -> None:
    """Save actual-versus-predicted and model feature-importance charts."""
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 7))
    ax.scatter(actual, predicted, alpha=0.7, color="#4c78a8")
    lower = float(min(actual.min(), predicted.min()))
    upper = float(max(actual.max(), predicted.max()))
    ax.plot([lower, upper], [lower, upper], "r--", linewidth=2)
    ax.set(
        title="Used-Car Price: Actual vs Predicted",
        xlabel="Actual selling price (lakhs)",
        ylabel="Predicted selling price (lakhs)",
    )
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "actual_vs_predicted.png", dpi=150)
    plt.close(fig)

    preprocessor = model.named_steps["preprocessor"]
    regressor = model.named_steps["regressor"]
    importances = pd.Series(
        regressor.feature_importances_,
        index=preprocessor.get_feature_names_out(),
    ).nlargest(12).sort_values()
    fig, ax = plt.subplots(figsize=(9, 6))
    importances.plot(kind="barh", ax=ax, color="#59a14f")
    ax.set(
        title="Top Random-Forest Feature Importances",
        xlabel="Importance",
        ylabel="",
    )
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "feature_importance.png", dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate a used-car price regression model."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help=f"CSV file path (default: {DEFAULT_DATA_PATH})",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of observations reserved for testing (default: 0.2)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory for charts (default: {DEFAULT_OUTPUT_DIR})",
    )
    args = parser.parse_args()
    if not 0 < args.test_size < 1:
        parser.error("--test-size must be between 0 and 1")
    return args


def main() -> None:
    args = parse_args()
    data = load_dataset(args.data, reference_year=date.today().year)
    model, actual, predicted, results = train_and_evaluate(data, args.test_size)

    mae = mean_absolute_error(actual, predicted)
    rmse = mean_squared_error(actual, predicted) ** 0.5
    r2 = r2_score(actual, predicted)
    print(f"Valid observations: {len(data)}")
    print(f"Test MAE:  {mae:.2f} lakh")
    print(f"Test RMSE: {rmse:.2f} lakh")
    print(f"Test R2:   {r2:.4f}")
    print("\nLargest absolute prediction errors:")
    print(results.nlargest(5, "Absolute_Error").round(2).to_string())

    save_charts(model, actual, predicted, args.output_dir)
    print(f"\nCharts saved to: {args.output_dir.resolve()}")
    print(
        "\nNote: the CSV does not include horsepower or fuel-economy mileage. "
        "Car_Name is used as a model/goodwill proxy; Driven_kms is odometer usage."
    )


if __name__ == "__main__":
    main()