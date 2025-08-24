# app/strategies/breakout_v2.py
from __future__ import annotations
import pandas as pd
from strategies.base import Strategy, as_series, ensure_ohlc
from indicators.features import add_indicators

class BollingerBreakoutV2(Strategy):
    name = "Bollinger Breakout (filtered)"

    def __init__(self, width_quantile=0.60, atr_mult_stop=1.5, rsi_block_long=75):
        self.width_quantile = width_quantile
        self.atr_mult_stop = atr_mult_stop
        self.rsi_block_long = rsi_block_long

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        out = ensure_ohlc(df)
        need = {"bb_mid","bb_low","bb_high","rsi14","atr14","sma50","sma200"}
        if any(n not in out.columns for n in need):
            out = add_indicators(out)

        mid  = as_series(out, "bb_mid")
        low  = as_series(out, "bb_low")
        high = as_series(out, "bb_high")
        close = as_series(out, "close")
        rsi = as_series(out, "rsi14")
        sma50 = as_series(out, "sma50")
        sma200 = as_series(out, "sma200")
        atr = as_series(out, "atr14")

        # Bollinger width and volatility gate (rolling quantile)
        bb_width = (high - low) / mid.clip(lower=1e-9)
        thr = bb_width.rolling(200, min_periods=50).quantile(self.width_quantile).bfill()
        vol_ok = bb_width > thr

        trend_up = sma50 > sma200
        trend_dn = sma50 < sma200

        # Entries
        long_entry  = (close.shift(1) <= high.shift(1)) & (close > high) & vol_ok & trend_up & (rsi < self.rsi_block_long)
        short_entry = (close.shift(1) >= low.shift(1))  & (close < low)  & vol_ok & trend_dn

        # Exits (for drawing stops only; execution is outside this function)
        entry_px_long  = close.where(long_entry).ffill()
        entry_px_short = close.where(short_entry).ffill()
        long_stop  = entry_px_long  - self.atr_mult_stop * atr
        short_stop = entry_px_short + self.atr_mult_stop * atr

        out["buy_signal"]  = long_entry.fillna(False)
        out["sell_signal"] = short_entry.fillna(False)
        out["atr_stop_long"]  = long_stop
        out["atr_stop_short"] = short_stop

        return out
