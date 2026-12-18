"""Lightweight LSTM with a chronological 12-hour holdout.

The Min-Max scaler is fitted on the training portion only. Two evaluation
modes are reported:

* one-step, teacher-forced predictions on the held-out hours;
* a recursive 12-hour forecast started from the last training window.

The recursive forecast is the deployment-like mode: each prediction is fed
back as the next input, so errors can accumulate over the horizon.
"""

import json
import os

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import tensorflow as tf
from tensorflow.keras.layers import Dense, Input, LSTM
from tensorflow.keras.models import Sequential

HORIZON = 12
SEQ_LEN = 10
EPOCHS = 20
BATCH_SIZE = 8
SEED = 42
METRICS_FILE = "lstm_metrics.json"
SCALER_FILE = "scaler_params.json"
FORECAST_FILE = "lstm_forecast.csv"
FIGURE_FILE = "lstm_pred_plot.png"


def error_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    mse = mean_squared_error(actual, predicted)
    return {
        "mse": float(mse),
        "rmse": float(np.sqrt(mse)),
        "mae": float(mean_absolute_error(actual, predicted)),
    }


def main() -> None:
    tf.keras.utils.set_random_seed(SEED)

    df = pd.read_csv("processed_soil_moisture.csv")
    train_end = len(df) - HORIZON
    test = df.iloc[train_end:].copy()

    train_values = df["smoothed_moisture"].to_numpy()[:train_end].reshape(-1, 1)
    scaler = MinMaxScaler(feature_range=(0.0, 1.0))
    scaler.fit(train_values)

    scaled = scaler.transform(
        df["smoothed_moisture"].to_numpy().reshape(-1, 1)
    ).reshape(-1)

    features = []
    targets = []
    for index in range(SEQ_LEN, train_end):
        features.append(scaled[index - SEQ_LEN:index])
        targets.append(scaled[index])

    features = np.asarray(features).reshape(-1, SEQ_LEN, 1)
    targets = np.asarray(targets)

    model = Sequential(
        [
            Input(shape=(SEQ_LEN, 1)),
            LSTM(50),
            Dense(1),
        ]
    )
    model.compile(optimizer="adam", loss="mean_squared_error")
    model.fit(
        features,
        targets,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        shuffle=False,
        verbose=0,
    )

    # One-step predictions on the held-out hours, using the true history.
    one_step_scaled = []
    for index in range(train_end, len(df)):
        window = scaled[index - SEQ_LEN:index]
        prediction = model.predict(window.reshape(1, SEQ_LEN, 1), verbose=0)
        one_step_scaled.append(prediction[0, 0])
    one_step = scaler.inverse_transform(
        np.asarray(one_step_scaled).reshape(-1, 1)
    ).reshape(-1)

    # Recursive 12-hour forecast from the last training window.
    window = scaled[train_end - SEQ_LEN:train_end].copy()
    recursive_scaled = []
    for _ in range(HORIZON):
        prediction = model.predict(window.reshape(1, SEQ_LEN, 1), verbose=0)
        recursive_scaled.append(prediction[0, 0])
        window = np.append(window[1:], prediction[0, 0])
    recursive = scaler.inverse_transform(
        np.asarray(recursive_scaled).reshape(-1, 1)
    ).reshape(-1)

    actual = test["smoothed_moisture"].to_numpy()
    metrics = {
        "horizon_hours": HORIZON,
        "sequence_length": SEQ_LEN,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "train_rows": int(train_end),
        "test_rows": int(len(test)),
        "one_step": error_metrics(actual, one_step),
        "recursive_12_step": error_metrics(actual, recursive),
    }
    with open(METRICS_FILE, "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)

    scaler_params = {
        "feature_range": [0.0, 1.0],
        "data_min": float(scaler.data_min_[0]),
        "data_max": float(scaler.data_max_[0]),
    }
    with open(SCALER_FILE, "w", encoding="utf-8") as handle:
        json.dump(scaler_params, handle, indent=2)

    pd.DataFrame(
        {
            "time": test["time"].to_numpy(),
            "actual": actual,
            "one_step": one_step,
            "recursive_12_step": recursive,
        }
    ).to_csv(FORECAST_FILE, index=False)

    print("One-step holdout:")
    print(
        "  MSE {mse:.3f}  RMSE {rmse:.3f}  MAE {mae:.3f}".format(
            **metrics["one_step"]
        )
    )
    print("Recursive 12-hour holdout:")
    print(
        "  MSE {mse:.3f}  RMSE {rmse:.3f}  MAE {mae:.3f}".format(
            **metrics["recursive_12_step"]
        )
    )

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
        actual,
        color="#d62728",
        s=28,
        zorder=4,
        label="Held-out actual",
    )
    ax.plot(
        test["time"],
        one_step,
        "o",
        color="#ff7f0e",
        markersize=4,
        label="LSTM one-step prediction",
    )
    ax.plot(
        test["time"],
        recursive,
        color="#2ca02c",
        linestyle="--",
        linewidth=2.0,
        label="LSTM recursive 12-hour forecast",
    )
    ax.set_xlabel("Time (hours)")
    ax.set_ylabel("Soil moisture (%)")
    ax.set_title("LSTM: one-step and recursive 12-hour holdout forecasts")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(FIGURE_FILE, bbox_inches="tight")
    print(f"Saved {FIGURE_FILE}")
    print(f"Saved {FORECAST_FILE}")
    print(f"Saved {METRICS_FILE}")
    print(f"Saved {SCALER_FILE}")


if __name__ == "__main__":
    main()
