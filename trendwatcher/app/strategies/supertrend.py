from __future__ import annotations
import numpy as np, pandas as pd, talib as ta
from .base import Strategy, _to_signal_df, as_series

def _supertrend(high, low, close, period=10, multiplier=3.0):
    hl2 = (high + low) / 2.0
    atr = ta.ATR(high, low, close, timeperiod=period)

    upperband = hl2 + multiplier * atr
    lowerband = hl2 - multiplier * atr

    n = len(close)
    st = np.full(n, np.nan)
    trend = np.full(n, 1)  # +1 up, -1 down

    # initialize
    st[0] = lowerband[0]
    trend[0] = 1

    for i in range(1, n):
        # final upper/lower bands
        if upperband[i] < (st[i-1] if trend[i-1] == -1 else upperband[i]):
            final_upper = upperband[i]
        else:
            final_upper = st[i-1] if trend[i-1] == -1 else upperband[i]

        if lowerband[i] > (st[i-1] if trend[i-1] == 1 else lowerband[i]):
            final_lower = lowerband[i]
        else:
            final_lower = st[i-1] if trend[i-1] == 1 else lowerband[i]

        # flip logic
        if close[i] > (st[i-1] if trend[i-1] == -1 else final_upper):
            trend[i] = 1
        elif close[i] < (st[i-1] if trend[i-1] == 1 else final_lower):
            trend[i] = -1
        else:
            trend[i] = trend[i-1]

        st[i] = final_lower if trend[i] == 1 else final_upper

    return st, trend  # line, direction

class SupertrendRSI(Strategy):
    name = "Supertrend (ATR) + RSI filter"
    period = 10
    mult = 3.0
    rsi_buy = 52
    rsi_sell = 48

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        h = as_series(out, "high").to_numpy(dtype="float64")
        l = as_series(out, "low").to_numpy(dtype="float64")
        c = as_series(out, "close").to_numpy(dtype="float64")
        rsi = ta.RSI(c, timeperiod=14)

        st_line, st_dir = _supertrend(h, l, c, period=self.period, multiplier=self.mult)

        long = (c > st_line) & (st_dir == 1) & (rsi >= self.rsi_buy)
        exit_long = (c < st_line) | (rsi <= self.rsi_sell)

        # no explicit shorts in this variant (momentum long-only)
        signal = np.where(long, 1, np.where(exit_long, -1, 0))
        return _to_signal_df(out, pd.Series(signal, index=out.index))
