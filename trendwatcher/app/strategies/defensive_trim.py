from __future__ import annotations
import numpy as np, pandas as pd
from .base import Strategy, ensure_ohlc, as_series, _to_signal_df

def _ensure_bbands(df: pd.DataFrame, window: int = 20, k: float = 2.0) -> pd.DataFrame:
    out = ensure_ohlc(df).copy()
    close = pd.to_numeric(as_series(out, "close"), errors="coerce")

    # create if missing
    if not {"bb_mid","bb_upper","bb_lower"}.issubset(out.columns):
        ma = close.rolling(window, min_periods=window).mean()
        sd = close.rolling(window, min_periods=window).std(ddof=0)
        out["bb_mid"]   = ma
        out["bb_upper"] = ma + k*sd
        out["bb_lower"] = ma - k*sd

    # aliases used by some strategies
    if "bb_low"  not in out.columns: out["bb_low"]  = out["bb_lower"]
    if "bb_up"   not in out.columns: out["bb_up"]   = out["bb_upper"]
    if "bb_high" not in out.columns: out["bb_high"] = out["bb_upper"]
    return out

def _ensure_rsi(df: pd.DataFrame, length: int = 14) -> pd.DataFrame:
    out = df.copy()
    if "rsi14" not in out.columns:
        close = pd.to_numeric(as_series(out, "close"), errors="coerce")
        delta = close.diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)
        ag = gain.ewm(alpha=1/length, adjust=False, min_periods=length).mean()
        al = loss.ewm(alpha=1/length, adjust=False, min_periods=length).mean()
        rs = ag / al.replace(0, np.nan)
        out["rsi14"] = 100 - (100/(1+rs))
    return out

class DefensiveTrim(Strategy):
    name = "Defensive trim (sell bias)"

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        out = _ensure_bbands(df)
        out = _ensure_rsi(out)

        rsi14   = as_series(out, "rsi14")
        close   = as_series(out, "close")
        bb_high = as_series(out, "bb_high")
        bb_low  = as_series(out, "bb_low")

        sell = (rsi14 > 70) | (close > bb_high)
        buy  = (rsi14 < 30) & (close < bb_low)

        signal = np.where(sell, -1, np.where(buy, 1, 0)).astype(int)
        return _to_signal_df(out, pd.Series(signal, index=out.index))
