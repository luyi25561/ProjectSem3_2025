"""Generate the simulated hourly soil-moisture dataset.

The pot is not watered during the record. Moisture follows a slow exponential
drying trend with a small diurnal variation and additive sensor noise. The
record contains 200 hourly samples, i.e. about 8.3 days, which is well above
the two-day minimum required by the assignment.
"""

import numpy as np
import pandas as pd

HOURS = 200
SEED = 42
OUTPUT_FILE = "soil_moisture.csv"


def main() -> None:
    rng = np.random.default_rng(SEED)
    time = np.arange(HOURS)

    # Slow drying curve: 38 + 24 = 62 at t = 0, falling towards 38.
    base_trend = 38.0 + 24.0 * np.exp(-time / 96.0)
    # Daytime evaporation is slightly stronger than night-time loss.
    diurnal = 2.2 * np.sin(2.0 * np.pi * (time - 8.0) / 24.0)
    noise = rng.normal(0.0, 1.0, size=HOURS)

    moisture = np.clip(base_trend + diurnal + noise, 25.0, 75.0)

    timestamp = pd.Timestamp("2026-12-01 00:00") + pd.to_timedelta(time, unit="h")
    frame = pd.DataFrame(
        {
            "timestamp": timestamp,
            "time": time,
            "soil_moisture": moisture,
        }
    )
    frame.to_csv(OUTPUT_FILE, index=False)

    print(f"Wrote {len(frame)} hourly rows to {OUTPUT_FILE}")
    print(frame.head().to_string(index=False))


if __name__ == "__main__":
    main()
