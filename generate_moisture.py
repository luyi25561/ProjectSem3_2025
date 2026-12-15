import pandas as pd
import numpy as np

# 一共生成 200 个时间点
time = np.arange(0, 200)
# 基础缓慢变化 + 随机扰动
base_trend = 45 + 15 * np.sin(time / 20)
noise = np.random.normal(0, 3, size=len(time))
moisture = base_trend + noise
# 限制在合理区间
moisture = np.clip(moisture, 20, 80)

df = pd.DataFrame({
    "time": time,
    "soil_moisture": moisture
})
df.to_csv("soil_moisture.csv", index=False)
print("soil_moisture.csv 生成完成")
