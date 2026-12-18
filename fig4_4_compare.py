"""Draw the model comparison for the technical report (Figure 4.4).

The script reads the predictions saved by linear_pred.py and lstm_pred.py, so
the comparison figure always matches the reported metrics.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

HORIZON = 12
FIGURE_FILE = "fig4_4.png"


def main() -> None:
    df = pd.read_csv("processed_soil_moisture.csv")
    linear = pd.read_csv("linear_forecast.csv")
    lstm = pd.read_csv("lstm_forecast.csv")

    train_end = len(df) - HORIZON
    boundary = df["time"].iloc[train_end - 1]

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(12, 8),
        dpi=300,
        gridspec_kw={"height_ratios": [1.25, 1.0]},
    )

    axes[0].plot(
        df["time"],
        df["smoothed_moisture"],
        color="#1f77b4",
        linewidth=1.7,
        label="Smoothed measured moisture",
    )
    axes[0].axvline(boundary, color="black", linestyle=":", linewidth=1.0)
    axes[0].plot(
        linear["time"],
        linear["prediction"],
        color="#2ca02c",
        linestyle="--",
        linewidth=1.8,
        label="Linear regression",
    )
    axes[0].plot(
        lstm["time"],
        lstm["recursive_12_step"],
        color="#d62728",
        linestyle="--",
        linewidth=1.8,
        label="LSTM",
    )
    axes[0].set_ylabel("Soil moisture (%)")
    axes[0].set_title("Full record and 12-hour holdout forecasts")
    axes[0].legend(loc="upper right")
    axes[0].grid(alpha=0.3)

    # Enlarged view: the last 36 hours before the boundary and the holdout.
    start_time = boundary - 36
    axes[1].plot(
        df["time"],
        df["smoothed_moisture"],
        color="#1f77b4",
        linewidth=2.0,
        label="Smoothed measured moisture",
    )
    axes[1].axvline(boundary, color="black", linestyle=":", linewidth=1.0)
    axes[1].plot(
        linear["time"],
        linear["prediction"],
        color="#2ca02c",
        linestyle="--",
        linewidth=2.0,
        label="Linear regression 12-hour forecast",
    )
    axes[1].plot(
        lstm["time"],
        lstm["recursive_12_step"],
        color="#d62728",
        linestyle="--",
        linewidth=2.0,
        label="LSTM recursive 12-hour forecast",
    )
    axes[1].set_xlim(start_time, df["time"].max())
    axes[1].set_xlabel("Time (hours)")
    axes[1].set_ylabel("Soil moisture (%)")
    axes[1].set_title("Enlarged view of the held-out 12 hours")
    axes[1].legend(loc="upper right")
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIGURE_FILE, bbox_inches="tight")
    print(f"Saved {FIGURE_FILE}")


if __name__ == "__main__":
    main()
