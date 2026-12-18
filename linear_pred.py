"""Linear-regression baseline with a chronological 12-hour holdout.

The last 12 hourly samples are never used for fitting. The model is fitted on
the first len(df) - 12 samples and then evaluated on those 12 held-out hours.
"""

import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

HORIZON = 12
METRICS_FILE = "linear_metrics.json"
FORECAST_FILE = "linear_forecast.csv"
FIGURE_FILE = "linear_pred_plot.png"


def main() -> None:
    df = pd.read_csv("processed_soil_moisture.csv")

    train_end = len(df) - HORIZON
    train = df.iloc[:train_end].copy()
    test = df.iloc[train_end:].copy()

    model = LinearRegression()
    model.fit(train[["time"]], train["smoothed_moisture"])
    predicted = model.predict(test[["time"]])

    mse = mean_squared_error(test["smoothed_moisture"], predicted)
    rmse = float(np.sqrt(mse))
    mae = mean_absolute_error(test["smoothed_moisture"], predicted)

    metrics = {
        "horizon_hours": HORIZON,
        "train_rows": int(train_end),
        "test_rows": int(len(test)),
        "slope": float(model.coef_[0]),
        "intercept": float(model.intercept_),
        "mse": float(mse),
        "rmse": rmse,
        "mae": float(mae),
    }
    with open(METRICS_FILE, "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)

    pd.DataFrame(
        {
            "time": test["time"].to_numpy(),
            "actual": test["smoothed_moisture"].to_numpy(),
            "prediction": predicted,
        }
    ).to_csv(FORECAST_FILE, index=False)

    print(f"Slope: {model.coef_[0]:.4f}")
    print(f"Intercept: {model.intercept_:.4f}")
    print(f"12-hour holdout MSE:  {mse:.3f}")
    print(f"12-hour holdout RMSE: {rmse:.3f}")
    print(f"12-hour holdout MAE:  {mae:.3f}")

    fig, ax = plt.subplots(figsize=(12, 5), dpi=300)
    ax.plot(
        df["time"],
        df["smoothed_moisture"],
        color="#1f77b4",
        linewidth=1.8,
        label="Smoothed measured moisture",
    )
    ax.axvline(
        df["time"].iloc[train_end - 1],
        color="black",
        linestyle=":",
        linewidth=1.0,
        label="Training / holdout boundary",
    )
    ax.scatter(
        test["time"],
        test["smoothed_moisture"],
        color="#d62728",
        s=28,
        zorder=4,
        label="Held-out actual",
    )
    ax.plot(
        test["time"],
        predicted,
        color="#2ca02c",
        linestyle="--",
        linewidth=2.0,
        label="Linear regression 12-hour forecast",
    )
    ax.set_xlabel("Time (hours)")
    ax.set_ylabel("Soil moisture (%)")
    ax.set_title("Linear regression: 12-hour holdout forecast")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIGURE_FILE, bbox_inches="tight")
    print(f"Saved {FIGURE_FILE}")
    print(f"Saved {FORECAST_FILE}")
    print(f"Saved {METRICS_FILE}")


if __name__ == "__main__":
    main()
