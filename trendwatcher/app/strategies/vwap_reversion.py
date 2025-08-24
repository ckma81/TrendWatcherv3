from __future__ import annotations
import numpy as np, pandas as pd, talib as ta
from .base import Strategy, _to_signal_df, as_series

class VWAPMeanReversion(Strategy):
    name = "VWAP mean reversion (intraday)"
    dev_pct = 0.35 / 100.0  # 0.35%
    rsi_buy = 40
    rsi_sell = 60

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        h = as_series(out, "high")
        l = as_series(out, "low")
        c = as_series(out, "close")
        v = as_series(out, "volume").fillna(0.0)

        typical = (h + l + c) / 3.0
        cum_pv = (typical * v).cumsum()
        cum_v  = v.cumsum().replace(0, np.nan)
        vwap = cum_pv / cum_v

        rsi = ta.RSI(c.to_numpy(dtype="float64"), timeperiod=14)

        dist = (c - vwap) / vwap
        buy  = (dist <= -self.dev_pct) & (rsi <= self.rsi_buy)
        sell = (dist >=  self.dev_pct) | (rsi >= self.rsi_sell) | (c >= vwap)

        signal = np.where(buy, 1, np.where(sell, -1, 0))
        out["vwap"] = vwap
        return _to_signal_df(out, pd.Series(signal, index=out.index))