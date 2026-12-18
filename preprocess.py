"""Denoise the raw series and add a Min-Max scaled column for analysis.

The moving average is causal: the value at time t is the mean of the current
sample and the four preceding samples. The scaled column is used for the
exploratory plot and for reporting; the LSTM script fits its own Min-Max
scaler on the training portion only.
"""

import pandas as pd

WINDOW_SIZE = 5
OUTPUT_FILE = "processed_soil_moisture.csv"


def main() -> None:
    df = pd.read_csv("soil_moisture.csv")

    # Causal moving average. The first WINDOW_SIZE - 1 rows are incomplete.
    df["smoothed_moisture"] = (
        df["soil_moisture"].rolling(window=WINDOW_SIZE, center=False).mean()
    )
    df = df.dropna().reset_index(drop=True)

    # Min-Max scaling of the smoothed series for visualisation and reporting.
    min_val = df["smoothed_moisture"].min()
    max_val = df["smoothed_moisture"].max()
    df["normalized_moisture"] = (
        df["smoothed_moisture"] - min_val
    ) / (max_val - min_val)

    df.to_csv(OUTPUT_FILE, index=False)

    print(f"Wrote {len(df)} processed rows to {OUTPUT_FILE}")
    print(f"Minimum smoothed moisture: {min_val:.3f}")
    print(f"Maximum smoothed moisture: {max_val:.3f}")

    # Preview used in the technical report (Table 4.1).
    preview = df[
        [
            "time",
            "soil_moisture",
            "smoothed_moisture",
            "normalized_moisture",
        ]
    ].head(10)
    print("\nFirst 10 processed samples:")
    print(preview.to_string(index=False))


if __name__ == "__main__":
    main()
