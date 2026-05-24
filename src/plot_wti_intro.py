"""
Make a simple WTI price chart for the introduction of the report.

This script reads the WTI price series from the repo, plots the price
over time, adds a few event labels, and saves the figure into report/.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
WTI_FILE = PROJECT_ROOT / "data" / "fred" / "wti_dcoilwtico.csv"
OUTPUT_FILE = PROJECT_ROOT / "report" / "wti_price_timeline.png"


def main():
    # Load the WTI price data.
    df = pd.read_csv(WTI_FILE, parse_dates=["date"])
    df = df.dropna().sort_values("date")

    # Keep the date range used in the report.
    df = df[
        (df["date"] >= "2021-01-01") &
        (df["date"] <= "2025-12-31")
    ].copy()

    # A few events we want to point out in the chart.
    events = [
        ("2022-02-24", "Russia invades Ukraine", (12, 18)),
        ("2023-04-02", "OPEC+ cuts announced", (12, 18)),
        ("2023-10-07", "Middle East conflict", (12, -32)),
    ]

    fig, ax = plt.subplots(figsize=(9.2, 3.8))

    # Main price line.
    ax.plot(df["date"], df["wti"], color="#1f4e79", linewidth=2.2)
    ax.set_xlabel("Date")
    ax.set_ylabel("USD per barrel")
    ax.grid(True, alpha=0.25)

    # Remove extra borders so the chart looks cleaner.
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Add one label for each event.
    for event_date, label, offset in events:
        event_date = pd.Timestamp(event_date)

        # Find the closest date in the WTI data.
        closest_row = df.iloc[(df["date"] - event_date).abs().argsort()[:1]]
        x_value = closest_row["date"].iloc[0]
        y_value = float(closest_row["wti"].iloc[0])

        ax.axvline(x_value, color="#8c8c8c", linestyle="--", linewidth=1)
        ax.annotate(
            label,
            xy=(x_value, y_value),
            xytext=offset,
            textcoords="offset points",
            fontsize=8.5,
            arrowprops=dict(arrowstyle="->", lw=0.8, color="#555555"),
            bbox=dict(
                boxstyle="round,pad=0.25",
                fc="white",
                ec="#cccccc",
                alpha=0.95,
            ),
        )

    fig.tight_layout()
    fig.savefig(OUTPUT_FILE, dpi=220, bbox_inches="tight")
    print(f"Saved figure to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
