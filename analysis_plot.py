"""Compute descriptive statistics and draw the exploratory time-series plot."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

STATISTICS_FILE = "descriptive_statistics.csv"
FIGURE_FILE = "moisture_plot.png"


def main() -> None:
    df = pd.read_csv("processed_soil_moisture.csv")

    statistics = df["smoothed_moisture"].describe()
    statistics.to_csv(STATISTICS_FILE, header=["value"])
    print("===== Soil Moisture Statistics =====")
    print(statistics.to_string())

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), dpi=300)

    axes[0].plot(
        df["time"],
        df["soil_moisture"],
        color="#9ecae1",
        linewidth=1.0,
        alpha=0.75,
        label="Raw data",
    )
    axes[0].plot(
        df["time"],
        df["smoothed_moisture"],
        color="#1f77b4",
        linewidth=2.0,
        label="Smoothed (5-hour moving average)",
    )
    axes[0].set_ylabel("Soil moisture (%)")
    axes[0].set_title("Soil moisture time series")
    axes[0].legend(loc="upper right")
    axes[0].grid(alpha=0.3)

    axes[1].plot(
        df["time"],
        df["normalized_moisture"],
        color="#2ca02c",
        linewidth=2.0,
        label="Normalized",
    )
    axes[1].set_xlabel("Time (hours)")
    axes[1].set_ylabel("Normalized value")
    axes[1].set_ylim(-0.05, 1.05)
    axes[1].legend(loc="upper right")
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIGURE_FILE, bbox_inches="tight")
    print(f"Saved {FIGURE_FILE}")
    print(f"Saved {STATISTICS_FILE}")


if __name__ == "__main__":
    main()
