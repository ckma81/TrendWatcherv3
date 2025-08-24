from __future__ import annotations
import numpy as np, pandas as pd, talib as ta
from .base import Strategy, _to_signal_df, as_series

class KeltnerSqueeze(Strategy):
    name = "Keltner squeeze breakout"
    ema_len = 20
    atr_len = 20
    atr_mult = 1.5
    bb_len = 20
    bb_mult = 2.0
    min_ratio = 0.75  # BB width / KC width threshold

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        h = as_series(out, "high").to_numpy(dtype="float64")
        l = as_series(out, "low").to_numpy(dtype="float64")
        c = as_series(out, "close").to_numpy(dtype="float64")

        mid = ta.EMA(c, timeperiod=self.ema_len)
        atr = ta.ATR(h, l, c, timeperiod=self.atr_len)
        kc_up = mid + self.atr_mult * atr
        kc_lo = mid - self.atr_mult * atr

        bb_up, bb_mid, bb_lo = ta.BBANDS(c, timeperiod=self.bb_len, nbdevup=self.bb_mult, nbdevdn=self.bb_mult, matype=0)
        bb_width = (bb_up - bb_lo)
        kc_width = (kc_up - kc_lo)

        squeeze = (bb_width / (kc_width + 1e-9)) < self.min_ratio
        breakout_up = (c > kc_up) & squeeze
        breakout_dn = (c < kc_lo) & squeeze

        # allow continuation while outside KC
        long = breakout_up | ((c > kc_up) & ~squeeze)
        short = breakout_dn | ((c < kc_lo) & ~squeeze)

        # symmetric exits: back inside KC
        exit_long = (c < kc_up)
        exit_short = (c > kc_lo)

        signal = np.where(long, 1, np.where(short | exit_long | exit_short, -1, 0))
        return _to_signal_df(out, pd.Series(signal, index=out.index))
