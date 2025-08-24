# app/strategies/trend_pullback.py
from __future__ import annotations

import numpy as np
import pandas as pd
from .base import Strategy, as_series, ensure_ohlc


class TrendPullback(Strategy):
    name = "Trend pullback (buy dips)"

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        # Make sure required columns exist with canonical names
        out = ensure_ohlc(df).copy()
        if out.empty:
            return out

        # Prefer indicators computed upstream; otherwise compute lightweight fallbacks
        close = pd.to_numeric(as_series(out, "close"), errors="coerce")
        sma20 = out["sma20"] if "sma20" in out.columns else close.rolling(20, min_periods=1).mean()
        sma50 = out["sma50"] if "sma50" in out.columns else close.rolling(50, min_periods=1).mean()
        sma200 = out["sma200"] if "sma200" in out.columns else close.rolling(200, min_periods=1).mean()
        rsi = out["rsi14"] if "rsi14" in out.columns else _rsi(close, 14)

        # Uptrend + pullback condition
        uptrend = sma50 > sma200
        pullback = (rsi < 35) & uptrend  # dip within uptrend

        # Simple position model: long when condition holds, flat otherwise
        # (optional debounce could be added here if you want fewer toggles)
        out["signal_long"] = pullback.astype(int)
        out["position"] = out["signal_long"].replace(0, np.nan).ffill().fillna(0).astype(int)

        return out


# ---- tiny RSI fallback (kept local to avoid extra imports) ----
def _rsi(s: pd.Series, n: int = 14) -> pd.Series:
    delta = s.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / n, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / n, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))
