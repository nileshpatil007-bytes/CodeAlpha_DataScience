"""Explore unemployment trends and the COVID-19 period in India's dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


DEFAULT_DATA_PATH = Path(r"D:\C DATA\Downloads\Unemployment in India.csv")
DEFAULT_OUTPUT_DIR = Path("unemployment_analysis_output")
RATE_COLUMN = "Estimated Unemployment Rate (%)"
EMPLOYED_COLUMN = "Estimated Employed"
PARTICIPATION_COLUMN = "Estimated Labour Participation Rate (%)"
REQUIRED_COLUMNS = {
    "Region",
    "Date",
    "Frequency",
    RATE_COLUMN,
    EMPLOYED_COLUMN,
    PARTICIPATION_COLUMN,
    "Area",
}


def load_dataset(path: Path) -> tuple[pd.DataFrame, int]:
    """Load, normalize, and validate the unemployment observations."""
    data = pd.read_csv(path)
    data.columns = data.columns.astype(str).str.strip()
    missing_columns = REQUIRED_COLUMNS.difference(data.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    original_rows = len(data)
    data = data.dropna(how="all").copy()

    for column in ("Region", "Date", "Frequency", "Area"):
        data[column] = data[column].astype("string").str.strip()
        data[column] = data[column].replace("", pd.NA)

    data["Date"] = pd.to_datetime(
        data["Date"], format="%d-%m-%Y", errors="coerce"
    )
    for column in (RATE_COLUMN, EMPLOYED_COLUMN, PARTICIPATION_COLUMN):
        data[column] = pd.to_numeric(data[column], errors="coerce")

    data["Frequency"] = data["Frequency"].str.lower()
    unexpected_frequencies = sorted(
        data["Frequency"].dropna().unique().tolist()
    )
    if unexpected_frequencies != ["monthly"]:
        raise ValueError(
            "Expected monthly observations only; found "
            f"{unexpected_frequencies}."
        )

    valid_columns = [
        "Region",
        "Date",
        "Frequency",
        RATE_COLUMN,
        EMPLOYED_COLUMN,
        PARTICIPATION_COLUMN,
        "Area",
    ]
    data = data.dropna(subset=valid_columns)
    data = data.drop_duplicates(subset=["Region", "Date", "Area"])
    if data.empty:
        raise ValueError("No valid unemployment observations remain after cleaning.")

    return data.sort_values("Date").reset_index(drop=True), original_rows - len(data)


def covid_period_summary(data: pd.DataFrame) -> pd.DataFrame:
    """Summarize selected 2020 periods using arithmetic means of observations."""
    periods = {
        "Pre-lockdown (Jan-Feb)": data["Date"].between(
            "2020-01-01", "2020-02-29"
        ),
        "March 2020": data["Date"].between("2020-03-01", "2020-03-31"),
        "Lockdown shock (Apr-May)": data["Date"].between(
            "2020-04-01", "2020-05-31"
        ),
        "June 2020": data["Date"].between("2020-06-01", "2020-06-30"),
    }
    rows = []
    for label, mask in periods.items():
        subset = data.loc[mask]
        rows.append(
            {
                "Period": label,
                "Unemployment rate (%)": subset[RATE_COLUMN].mean(),
                "Labour participation rate (%)": subset[PARTICIPATION_COLUMN].mean(),
                "Observations": len(subset),
            }
        )
    return pd.DataFrame(rows).set_index("Period")


def save_trend_chart(data: pd.DataFrame, output_dir: Path) -> None:
    monthly = data.groupby("Date")[RATE_COLUMN].mean()
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.plot(monthly.index, monthly.values, marker="o", linewidth=2)
    ax.axvspan(
        pd.Timestamp("2020-04-01"),
        pd.Timestamp("2020-05-31"),
        color="tomato",
        alpha=0.16,
        label="April-May 2020 lockdown period",
    )
    ax.set(
        title="Average unemployment rate across reported region-area observations",
        xlabel="Month",
        ylabel="Estimated unemployment rate (%)",
    )
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "monthly_unemployment_trend.png", dpi=150)
    plt.close(fig)


def save_covid_chart(summary: pd.DataFrame, output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    summary["Unemployment rate (%)"].plot(
        kind="bar", ax=ax, color="#4c78a8"
    )
    ax.set(
        title="Unemployment before, during, and after the initial lockdown shock",
        xlabel="",
        ylabel="Mean estimated unemployment rate (%)",
    )
    ax.tick_params(axis="x", labelrotation=15)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "covid_period_comparison.png", dpi=150)
    plt.close(fig)


def save_regional_shock_chart(data: pd.DataFrame, output_dir: Path) -> None:
    data_2020 = data.loc[data["Date"].dt.year.eq(2020)].copy()
    data_2020["Period"] = pd.NA
    data_2020.loc[data_2020["Date"].dt.month.isin([1, 2]), "Period"] = "Pre-lockdown"
    data_2020.loc[data_2020["Date"].dt.month.isin([4, 5]), "Period"] = "Apr-May"
    regional = data_2020.dropna(subset=["Period"]).pivot_table(
        index="Region", columns="Period", values=RATE_COLUMN, aggfunc="mean"
    )
    if not {"Pre-lockdown", "Apr-May"}.issubset(regional.columns):
        return

    change = (regional["Apr-May"] - regional["Pre-lockdown"]).dropna()
    largest_changes = change.sort_values().tail(10)
    fig, ax = plt.subplots(figsize=(10, 7))
    largest_changes.sort_values().plot(kind="barh", ax=ax, color="#e45756")
    ax.set(
        title="Largest regional increases: April-May vs January-February 2020",
        xlabel="Change in mean estimated unemployment rate (percentage points)",
        ylabel="Region",
    )
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "regional_covid_shock.png", dpi=150)
    plt.close(fig)


def save_calendar_month_chart(data: pd.DataFrame, output_dir: Path) -> None:
    monthly = data.groupby(data["Date"].dt.month)[RATE_COLUMN].mean()
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(monthly.index, monthly.values, color="#4c78a8")
    ax.set(
        title="Descriptive averages by calendar month (not a seasonal estimate)",
        xlabel="Calendar month",
        ylabel="Mean estimated unemployment rate (%)",
        xticks=range(1, 13),
        xticklabels=[
            "Jan", "Feb", "Mar", "Apr", "May", "Jun",
            "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
        ],
    )
    ax.text(
        0.01,
        0.98,
        "Only 14 months are available; April-May are affected by the 2020 shock.",
        transform=ax.transAxes,
        va="top",
        fontsize=9,
    )
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "calendar_month_pattern.png", dpi=150)
    plt.close(fig)


def report_insights(data: pd.DataFrame, summary: pd.DataFrame) -> None:
    pre_lockdown = float(
        summary.loc["Pre-lockdown (Jan-Feb)", "Unemployment rate (%)"]
    )
    lockdown = float(summary.loc["Lockdown shock (Apr-May)", "Unemployment rate (%)"])
    june = float(summary.loc["June 2020", "Unemployment rate (%)"])
    if pd.notna(pre_lockdown) and pd.notna(lockdown):
        change = lockdown - pre_lockdown
        print(
            f"COVID-period change: April-May averaged {lockdown:.2f}% versus "
            f"{pre_lockdown:.2f}% in January-February "
            f"(+{change:.2f} percentage points)."
        )
    if pd.notna(lockdown) and pd.notna(june):
        print(
            f"June 2020 averaged {june:.2f}%, "
            f"{lockdown - june:.2f} percentage points below April-May."
        )

    regional = data.groupby("Area")[RATE_COLUMN].mean()
    print("\nAverage unemployment rate by area across all reported months:")
    print(regional.round(2).to_string())

    calendar_month = data.groupby(data["Date"].dt.month)[RATE_COLUMN].mean()
    month_names = {
        month: pd.Timestamp(year=2000, month=month, day=1).strftime("%B")
        for month in calendar_month.index
    }
    peak_month = calendar_month.idxmax()
    lowest_month = calendar_month.idxmin()
    print("\nDescriptive averages by calendar month (%):")
    print(calendar_month.rename(index=month_names).round(2).to_string())
    print(
        f"Highest calendar-month average: {month_names[peak_month]} "
        f"({calendar_month.loc[peak_month]:.2f}%); lowest: "
        f"{month_names[lowest_month]} ({calendar_month.loc[lowest_month]:.2f}%)."
    )

    print(
        "\nInterpretation: These are unweighted averages of reported region-area "
        "records, not a population-weighted national rate. The timing and size of "
        "the 2020 spike are consistent with a severe lockdown-era labor-market "
        "shock, but this descriptive dataset alone cannot establish causation."
    )
    print(
        "Seasonality: The file spans only 14 months and less than one complete "
        "pre-COVID annual cycle, so recurring seasonal patterns cannot be "
        "identified reliably."
    )
    print(
        "Policy considerations: prioritize timely, region- and rural/urban-specific "
        "income and employment support during shocks; monitor participation and "
        "employment alongside unemployment; and collect longer, consistently "
        "disaggregated time series before setting seasonal policies."
    )


def analyze(data_path: Path, output_dir: Path) -> None:
    data, removed_rows = load_dataset(data_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Valid observations: {len(data)}")
    print(f"Rows removed during cleaning: {removed_rows}")
    print(f"Date range: {data['Date'].min():%B %Y} to {data['Date'].max():%B %Y}")
    print(f"Regions: {data['Region'].nunique()}; areas: {data['Area'].nunique()}")
    print(f"Overall mean unemployment rate: {data[RATE_COLUMN].mean():.2f}%")

    summary = covid_period_summary(data)
    print("\nCOVID-period summary (unweighted observation means):")
    print(summary.round(2).to_string())
    report_insights(data, summary)

    save_trend_chart(data, output_dir)
    save_covid_chart(summary.dropna(subset=["Unemployment rate (%)"]), output_dir)
    save_regional_shock_chart(data, output_dir)
    save_calendar_month_chart(data, output_dir)
    print(f"\nCharts saved to: {output_dir.resolve()}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze unemployment trends and the COVID-19 period."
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
        help=f"Directory for charts (default: {DEFAULT_OUTPUT_DIR})",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    analyze(args.data, args.output_dir)


if __name__ == "__main__":
    main()