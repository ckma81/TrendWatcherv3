from __future__ import annotations
import numpy as np, pandas as pd, talib as ta
from .base import Strategy, _to_signal_df, as_series

class DonchianTrend(Strategy):
    name = "Donchian breakout (ATR stop)"
    entry_len = 20
    exit_len = 10
    atr_per = 14
    atr_mult = 2.5

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        h = as_series(out, "high")
        l = as_series(out, "low")
        c = as_series(out, "close")
        atr = ta.ATR(h.to_numpy(), l.to_numpy(), c.to_numpy(), timeperiod=self.atr_per)

        hh = h.rolling(self.entry_len, min_periods=self.entry_len).max().shift(1)
        ll = l.rolling(self.exit_len,  min_periods=self.exit_len).min().shift(1)

        buy = c > hh
        # trailing stop = recent close - atr_mult * atr
        trail = c - self.atr_mult * pd.Series(atr, index=out.index)
        exit_long = (c < ll) | (c < trail)

        signal = np.where(buy, 1, np.where(exit_long, -1, 0))
        return _to_signal_df(out, pd.Series(signal, index=out.index))
