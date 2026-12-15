"""Sales prediction"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


DEFAULT_DATA_PATH = Path(r"D:\C DATA\Downloads\Advertising.csv")
DEFAULT_OUTPUT_DIR = Path("sales_prediction_output")
FEATURE_COLUMNS = ["TV", "Radio", "Newspaper"]
TARGET_COLUMN = "Sales"
REQUIRED_COLUMNS = set(FEATURE_COLUMNS + [TARGET_COLUMN])


def load_dataset(path: Path) -> tuple[pd.DataFrame, int]:
    """Load, clean, and validate advertising spend and sales observations."""
    data = pd.read_csv(path)
    data.columns = data.columns.astype(str).str.strip()
    missing_columns = REQUIRED_COLUMNS.difference(data.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    original_rows = len(data)
    data = data[FEATURE_COLUMNS + [TARGET_COLUMN]].dropna(how="all").copy()
    for column in FEATURE_COLUMNS + [TARGET_COLUMN]:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    data = data.replace([np.inf, -np.inf], np.nan)
    data = data.dropna(subset=FEATURE_COLUMNS + [TARGET_COLUMN])
    data = data.drop_duplicates(subset=FEATURE_COLUMNS + [TARGET_COLUMN])
    if data.empty:
        raise ValueError("No valid advertising observations remain after cleaning.")
    if (data[FEATURE_COLUMNS + [TARGET_COLUMN]] < 0).any().any():
        raise ValueError("Advertising spend and sales values must be non-negative.")

    return data.reset_index(drop=True), original_rows - len(data)


def train_and_evaluate(
    data: pd.DataFrame, test_size: float
) -> tuple[LinearRegression, pd.Series, pd.Series, pd.DataFrame]:
    """Fit linear regression on a random split and return holdout predictions."""
    features = data[FEATURE_COLUMNS]
    target = data[TARGET_COLUMN]
    test_rows = int(np.ceil(len(data) * test_size))
    if test_rows < 2 or len(data) - test_rows < 2:
        raise ValueError("The split must leave at least two rows in each partition.")

    train_features, test_features, train_target, test_target = train_test_split(
        features,
        target,
        test_size=test_size,
        random_state=42,
    )
    model = LinearRegression()
    model.fit(train_features, train_target)
    predictions = pd.Series(
        model.predict(test_features),
        index=test_features.index,
        name="Predicted_Sales",
    )
    results = pd.DataFrame(
        {
            "Actual_Sales": test_target,
            "Predicted_Sales": predictions,
        }
    )
    results["Residual"] = results["Actual_Sales"] - results["Predicted_Sales"]
    return model, test_target, predictions, results.sort_index()


def make_scenario_analysis(
    model: LinearRegression, data: pd.DataFrame
) -> pd.DataFrame:
    """Estimate a separate 10% spend increase for each channel at mean spend."""
    baseline = data[FEATURE_COLUMNS].mean()
    baseline_sales = float(model.predict(pd.DataFrame([baseline]))[0])
    rows = []
    for channel in FEATURE_COLUMNS:
        scenario = baseline.copy()
        scenario[channel] *= 1.1
        predicted_sales = float(model.predict(pd.DataFrame([scenario]))[0])
        rows.append(
            {
                "Channel": channel,
                "Mean_Spend": float(baseline[channel]),
                "Spend_Increase": float(baseline[channel] * 0.1),
                "Predicted_Sales": predicted_sales,
                "Change_vs_Baseline": predicted_sales - baseline_sales,
            }
        )
    return pd.DataFrame(rows).sort_values(
        "Change_vs_Baseline", ascending=False
    ).reset_index(drop=True)


def save_charts(
    actual: pd.Series,
    predicted: pd.Series,
    scenarios: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Save holdout prediction and channel budget-scenario charts."""
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(actual, predicted, alpha=0.75, color="#4c78a8")
    lower = float(min(actual.min(), predicted.min()))
    upper = float(max(actual.max(), predicted.max()))
    ax.plot([lower, upper], [lower, upper], "r--", linewidth=2)
    ax.set(
        title="Advertising Sales: Actual vs Predicted",
        xlabel="Actual sales",
        ylabel="Predicted sales",
    )
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "actual_vs_predicted.png", dpi=150)
    plt.close(fig)

    chart_data = scenarios.sort_values("Change_vs_Baseline")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(
        chart_data["Channel"],
        chart_data["Change_vs_Baseline"],
        color="#59a14f",
    )
    ax.set(
        title="Estimated Sales Change from a 10% Channel Spend Increase",
        xlabel="Predicted change in sales (at mean spend)",
        ylabel="Advertising channel",
    )
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "ad_spend_scenarios.png", dpi=150)
    plt.close(fig)


def analyze(data_path: Path, output_dir: Path, test_size: float) -> None:
    data, removed_rows = load_dataset(data_path)
    model, actual, predicted, results = train_and_evaluate(data, test_size)
    scenarios = make_scenario_analysis(model, data)

    mae = mean_absolute_error(actual, predicted)
    rmse = mean_squared_error(actual, predicted) ** 0.5
    r2 = r2_score(actual, predicted)
    output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_dir / "test_predictions.csv", index_label="Row")
    scenarios.to_csv(output_dir / "ad_spend_scenarios.csv", index=False)
    save_charts(actual, predicted, scenarios, output_dir)

    print(f"Valid observations: {len(data)}")
    print(f"Rows removed during cleaning: {removed_rows}")
    print(f"Selected predictors: {', '.join(FEATURE_COLUMNS)}")
    print(f"Test MAE:  {mae:.3f} sales units")
    print(f"Test RMSE: {rmse:.3f} sales units")
    print(f"Test R2:   {r2:.4f}")
    print("\nEstimated channel effects (holding the other channels constant):")
    coefficients = pd.Series(model.coef_, index=FEATURE_COLUMNS)
    print(
        coefficients.rename("Sales change per spend unit")
        .sort_values(ascending=False)
        .round(4)
        .to_string()
    )
    print("\nSeparate +10% spend scenarios at each channel's mean spend:")
    print(
        scenarios[
            ["Channel", "Mean_Spend", "Spend_Increase", "Change_vs_Baseline"]
        ]
        .round(3)
        .to_string(index=False)
    )
    best_channel = scenarios.iloc[0]
    print(
        f"\nMarketing insight: the strongest modeled +10% scenario is "
        f"{best_channel['Channel']} "
        f"(about {best_channel['Change_vs_Baseline']:.2f} additional sales units). "
        "Treat this as an observational association, not proof that changing "
        "the budget will cause the same result; validate with controlled tests."
    )
    print(
        "\nLimitation: this dataset has no dates, target-segment information, or "
        "campaign/platform detail beyond the three media columns. Results are "
        "random-holdout regression estimates, not a time-series forecast."
    )
    print(f"\nPredictions, scenarios, and charts saved to: {output_dir.resolve()}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict advertising sales and analyze spend scenarios."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help=f"CSV path (default: {DEFAULT_DATA_PATH})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory for prediction files and charts (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of observations reserved for testing (default: 0.2)",
    )
    args = parser.parse_args()
    if not 0 < args.test_size < 1:
        parser.error("--test-size must be between 0 and 1")
    return args


def main() -> None:
    args = parse_args()
    analyze(args.data, args.output_dir, args.test_size)


if __name__ == "__main__":
    main()