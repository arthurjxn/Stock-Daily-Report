import numpy as np
import pandas as pd
import yfinance as yf

df = yf.download("AAPL", period="1y", interval="1d", auto_adjust=False, progress=False)
if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)

close = df["Close"].dropna()
last_price = float(close.iloc[-1])
ret_20d = float(close.iloc[-1] / close.iloc[-21] - 1) * 100
vol_20d = float(close.pct_change().tail(20).std() * np.sqrt(252) * 100)

print(f"AAPL 最新收盘: ${last_price:.2f}")
print(f"过去20日涨跌: {ret_20d:+.2f}% | 年化波动率: {vol_20d:.1f}%")
