from __future__ import annotations
import numpy as np, pandas as pd
from .base import Strategy, ensure_ohlc, as_series, _to_signal_df

def _ensure_bbands(df: pd.DataFrame, window: int = 20, k: float = 2.0) -> pd.DataFrame:
    out = ensure_ohlc(df).copy()
    close = pd.to_numeric(as_series(out, "close"), errors="coerce")
    if not {"bb_mid","bb_upper","bb_lower"}.issubset(out.columns):
        ma = close.rolling(window, min_periods=window).mean()
        sd = close.rolling(window, min_periods=window).std(ddof=0)
        out["bb_mid"]   = ma
        out["bb_upper"] = ma + k*sd
        out["bb_lower"] = ma - k*sd
    if "bb_low"  not in out.columns: out["bb_low"]  = out["bb_lower"]
    if "bb_high" not in out.columns: out["bb_high"] = out["bb_upper"]
    return out

def _ensure_trend_feats(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    close = pd.to_numeric(as_series(out, "close"), errors="coerce")
    if "sma50"  not in out.columns:  out["sma50"]  = close.rolling(50,  min_periods=50).mean()
    if "sma200" not in out.columns:  out["sma200"] = close.rolling(200, min_periods=200).mean()
    if "rsi14"  not in out.columns:
        delta = close.diff()
        gain = delta.clip(lower=0); loss = -delta.clip(upper=0)
        ag = gain.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
        al = loss.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
        rs = ag / al.replace(0, np.nan)
        out["rsi14"] = 100 - (100/(1+rs))
    return out

class MeanReversionUp(Strategy):
    name = "Mean-reversion (uptrend)"

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        out = _ensure_bbands(df)
        out = _ensure_trend_feats(out)

        close  = as_series(out, "close")
        rsi14  = as_series(out, "rsi14")
        sma50  = as_series(out, "sma50")
        sma200 = as_series(out, "sma200")
        bb_low = as_series(out, "bb_low")
        bb_mid = as_series(out, "bb_mid")

        uptrend = (sma50 > sma200) & (sma200.diff() > 0)
        buy  = uptrend & (close < bb_low)
        sell = (close >= bb_mid) & (rsi14 > 55)

        signal = np.where(buy, 1, np.where(sell, -1, 0)).astype(int)
        return _to_signal_df(out, pd.Series(signal, index=out.index))
