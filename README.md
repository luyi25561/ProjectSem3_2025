# ProjectSem3_2025

Soil-moisture trend modelling and 12-hour forecasting for Project Semester 3.

The Raspberry Pi and FC-28 probe were not available during the project, so the
acquisition stage is simulated. The generated series contains 200 hourly
readings (about 8.3 days) with a slow drying trend, a small diurnal variation
and additive noise. The simulation and the analysis code are independent of the
data source: replacing `soil_moisture.csv` with real logger data does not
require changes to the preprocessing or modelling scripts.

## Files

| File | Purpose |
| --- | --- |
| `generate_moisture.py` | Generate the 200-hour simulated soil-moisture series |
| `preprocess.py` | Causal 5-hour moving-average denoising and Min-Max scaling |
| `analysis_plot.py` | Descriptive statistics and the raw/smoothed/normalized plot |
| `linear_pred.py` | Linear-regression baseline with a chronological 12-hour holdout |
| `lstm_pred.py` | Lightweight LSTM, one-step and recursive 12-hour forecasts |
| `fig4_4_compare.py` | Draw the comparison figure from the saved predictions |
| `soil_moisture.csv` | Raw simulated data |
| `processed_soil_moisture.csv` | Smoothed and normalized data used by the models |
| `linear_metrics.json`, `lstm_metrics.json` | Holdout metrics written by the model scripts |
| `scaler_params.json` | Min-Max parameters fitted on the training portion only |

## Run

```bash
python generate_moisture.py
python preprocess.py
python analysis_plot.py
python linear_pred.py
python lstm_pred.py
python fig4_4_compare.py
```

The last 12 hourly samples are held out. Both models are trained on the
preceding samples; the linear model extrapolates its fitted trend, and the LSTM
is rolled forward recursively for 12 steps. The comparison is therefore made on
the same 12-hour horizon and the same smoothed target series.

## Requirements

See `requirements.txt`.
