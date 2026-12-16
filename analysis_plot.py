import pandas as pd
import matplotlib.pyplot as plt

# 读取预处理好的数据
df = pd.read_csv("processed_soil_moisture.csv")

# 统计指标：均值、标准差、最大值、最小值
stats = df["smoothed_moisture"].describe()
print("===== Soil Moisture Statistics =====")
print(stats)

# 绘图
plt.figure(figsize=(12,5))
plt.plot(df["time"], df["soil_moisture"], label="Raw data", alpha=0.4)
plt.plot(df["time"], df["smoothed_moisture"], label="Smoothed (moving average)", linewidth=2)
plt.plot(df["time"], df["normalized_moisture"], label="Normalized", linewidth=2)
plt.xlabel("Time step")
plt.ylabel("Soil Moisture")
plt.legend()
plt.title("Soil moisture time series")
plt.grid(True)
plt.savefig("moisture_plot.png", dpi=300)
plt.show()
