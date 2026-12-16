import pandas as pd
import numpy as np

# 读取原始数据
df = pd.read_csv("soil_moisture.csv")

# 滑动平均降噪，窗口大小5
window_size = 5
df["smoothed_moisture"] = df["soil_moisture"].rolling(window=window_size, center=True).mean()
df = df.dropna()

# Min-Max 归一化到 [0,1]
min_val = df["smoothed_moisture"].min()
max_val = df["smoothed_moisture"].max()
df["normalized_moisture"] = (df["smoothed_moisture"] - min_val) / (max_val - min_val)

# 保存处理后的数据
df.to_csv("processed_soil_moisture.csv", index=False)

print("预处理完成！")
print(f"最小值：{min_val:.3f}，最大值：{max_val:.3f}")
print("输出文件：processed_soil_moisture.csv")
