# -*- coding: utf-8 -*-
"""
Created on Mon Mar  9 09:40:29 2026

@author: sumed
"""

import pandas as pd
import matplotlib.pyplot as plt

# Sample time series data (daily sales for 20 days)
data = {
    "day": pd.date_range(start="2025-01-01", periods=20, freq="D"),
    "sales": [20, 25, 30, 28, 32, 35, 40, 38, 37, 45,
              50, 52, 48, 55, 60, 58, 65, 62, 70, 75]
}

df = pd.DataFrame(data)
df.set_index("day", inplace=True)

# Calculate moving averages
df["MA_3"] = df["sales"].rolling(window=3).mean()   # 3-day moving average
df["MA_5"] = df["sales"].rolling(window=5).mean()   # 5-day moving average

print(df)

# Plot original data with moving averages
plt.figure(figsize=(10,5))
plt.plot(df.index, df["sales"], label="Original Sales", marker="o")
plt.plot(df.index, df["MA_3"], label="3-day Moving Avg", linestyle="--")
plt.plot(df.index, df["MA_5"], label="5-day Moving Avg", linestyle="--")
plt.legend()
plt.title("Moving Average in Time Series")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.show()
