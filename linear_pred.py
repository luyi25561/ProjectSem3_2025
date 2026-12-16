import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

df = pd.read_csv("processed_soil_moisture.csv")

X = df[["time"]]
y = df["smoothed_moisture"]

# 划分训练集、测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
print(f"MSE: {mse:.2f}")
print(f"Slope: {model.coef_[0]:.3f}, Intercept: {model.intercept_:.3f}")

# 预测往后12个时间步（对应题目里12h）
future_time = np.arange(df["time"].max() + 1, df["time"].max() + 13).reshape(-1,1)
future_pred = model.predict(future_time)

plt.figure(figsize=(12,5))
plt.plot(df["time"], y, label="Smoothed actual data")
plt.plot(X_test, y_pred, "ro", label="Test prediction")
plt.plot(future_time, future_pred, "g--", label="Future 12-step forecast")
plt.xlabel("Time step")
plt.ylabel("Soil Moisture")
plt.legend()
plt.title("Linear Regression Prediction of Soil Moisture")
plt.grid(True)
plt.savefig("linear_pred_plot.png", dpi=300)
plt.show()
