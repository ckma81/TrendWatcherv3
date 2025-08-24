from __future__ import annotations
import numpy as np, pandas as pd
from .base import Strategy, _to_signal_df, as_series

class Momentum(Strategy):
    name = "Momentum continuation"
    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        macd_hist = as_series(out, "macd_hist")
        close  = as_series(out, "close")
        sma20  = as_series(out, "sma20")
        rsi14  = as_series(out, "rsi14")

        buy  = (macd_hist > 0) & (close > sma20) & (rsi14 > 55)
        sell = (macd_hist < 0) | (rsi14 < 45)

        signal = np.where(buy, 1, np.where(sell, -1, 0)).astype(int)
        return _to_signal_df(out, pd.Series(signal, index=out.index))
