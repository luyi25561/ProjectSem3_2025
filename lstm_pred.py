import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error

df = pd.read_csv("processed_soil_moisture.csv")
data = df["smoothed_moisture"].values.reshape(-1, 1)

scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(data)

seq_len = 10
X, y = [], []
for i in range(seq_len, len(scaled_data)):
    X.append(scaled_data[i-seq_len:i, 0])
    y.append(scaled_data[i, 0])

X, y = np.array(X), np.array(y)
X = np.reshape(X, (X.shape[0], X.shape[1], 1))

split = int(0.8 * len(X))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

model = Sequential()
model.add(LSTM(units=50, return_sequences=False, input_shape=(X_train.shape[1], 1)))
model.add(Dense(1))
model.compile(optimizer="adam", loss="mean_squared_error")

model.fit(X_train, y_train, epochs=20, batch_size=8, verbose=1)

y_pred_test = model.predict(X_test)
y_pred_test = scaler.inverse_transform(y_pred_test)
y_test_inv = scaler.inverse_transform(y_test.reshape(-1,1))
mse = mean_squared_error(y_test_inv, y_pred_test)
print(f"LSTM Test MSE: {mse:.2f}")

last_seq = scaled_data[-seq_len:]
future_pred = []
for _ in range(12):
    pred = model.predict(last_seq.reshape(1, seq_len, 1), verbose=0)
    future_pred.append(pred[0,0])
    last_seq = np.append(last_seq[1:], pred, axis=0)
future_pred = scaler.inverse_transform(np.array(future_pred).reshape(-1,1))

y_inv = scaler.inverse_transform(y.reshape(-1,1))
time_axis = df["time"][seq_len:]

plt.figure(figsize=(12,5))
plt.plot(time_axis, y_inv, label="Smoothed actual")
plt.plot(time_axis[split:], y_pred_test, "ro", label="LSTM test predict")
future_time = np.arange(df["time"].max()+1, df["time"].max()+13)
plt.plot(future_time, future_pred, "g--", label="LSTM future 12-step forecast")

plt.xlabel("Time step")
plt.ylabel("Soil Moisture")
plt.legend()
plt.title("LSTM Prediction of Soil Moisture")
plt.grid(True)
plt.savefig("lstm_pred_plot.png", dpi=300)
plt.show()

