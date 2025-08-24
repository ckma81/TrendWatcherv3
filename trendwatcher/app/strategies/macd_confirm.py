from __future__ import annotations
import numpy as np, pandas as pd, talib as ta
from .base import Strategy, _to_signal_df, as_series

class MACDConfirm(Strategy):
    name = "MACD + trend confirmation"
    fast=12; slow=26; sig=9
    ema_fast=50; ema_slow=200

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        c = as_series(out, "close").to_numpy(dtype="float64")

        macd, macd_sig, macd_hist = ta.MACD(c, fastperiod=self.fast, slowperiod=self.slow, signalperiod=self.sig)
        ema_fast = ta.EMA(c, timeperiod=self.ema_fast)
        ema_slow = ta.EMA(c, timeperiod=self.ema_slow)

        trend_up = (ema_fast > ema_slow) & (pd.Series(ema_slow).diff() > 0).to_numpy()
        trend_dn = (ema_fast < ema_slow) & (pd.Series(ema_slow).diff() < 0).to_numpy()

        buy  = (macd_hist > 0) & trend_up
        sell = (macd_hist < 0) | trend_dn

        signal = np.where(buy, 1, np.where(sell, -1, 0))
        return _to_signal_df(out, pd.Series(signal, index=out.index))
