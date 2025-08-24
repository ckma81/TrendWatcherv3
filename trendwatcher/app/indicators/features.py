# app/indicators/features.py
from __future__ import annotations
import numpy as np
import pandas as pd

def add_indicators(df: pd.DataFrame, bb_window: int = 20, bb_k: float = 2.0) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()

    out = df.copy()

    # ---------- ensure datetime column ----------
    if "datetime" not in out.columns:
        if isinstance(out.index, pd.DatetimeIndex):
            out["datetime"] = out.index.tz_convert(None) if out.index.tz is not None else out.index

    # ---------- tolerant column resolver ----------
    def _col(*names: str) -> str | None:
        low = [str(c).lower() for c in out.columns]
        for nm in names:
            n = nm.lower()
            # exact
            for i, lc in enumerate(low):
                if lc == n:
                    return out.columns[i]
            # contains
            for i, lc in enumerate(low):
                if n in lc:
                    return out.columns[i]
        return None

    # ---------- canonical OHLC ----------
    oc = _col("open"); hc = _col("high"); lc = _col("low")
    cc = _col("close", "adj_close", "adjclose")

    out["open"]  = pd.to_numeric(out[oc], errors="coerce")  if oc else np.nan
    out["high"]  = pd.to_numeric(out[hc], errors="coerce")  if hc else np.nan
    out["low"]   = pd.to_numeric(out[lc], errors="coerce")  if lc else np.nan
    if cc is None:
        raise KeyError("No close/adj_close column found")
    out["close"] = pd.to_numeric(out[cc], errors="coerce")

    # ---------- SMAs ----------
    if "sma20"  not in out.columns:  out["sma20"]  = out["close"].rolling(20,  min_periods=20).mean()
    if "sma50"  not in out.columns:  out["sma50"]  = out["close"].rolling(50,  min_periods=50).mean()
    if "sma200" not in out.columns:  out["sma200"] = out["close"].rolling(200, min_periods=200).mean()

    # ---------- RSI(14) ----------
    if "rsi14" not in out.columns:
        delta = out["close"].diff()
        up = delta.clip(lower=0.0)
        down = -delta.clip(upper=0.0)
        roll_up = up.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
        roll_down = down.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
        rs = roll_up / roll_down
        out["rsi14"] = 100 - (100 / (1 + rs))

    # ---------- ATR(14) ----------
    if "atr14" not in out.columns:
        hl = (out["high"] - out["low"]).abs()
        hc = (out["high"] - out["close"].shift()).abs()
        lc2 = (out["low"] - out["close"].shift()).abs()
        tr = pd.concat([hl, hc, lc2], axis=1).max(axis=1)
        out["atr14"] = tr.ewm(alpha=1/14, adjust=False, min_periods=14).mean()

    # ---------- Bollinger Bands (canonical names) ----------
    # Try to alias pre-existing alternative names first
    alias = {
        "bb_mid":  ["bb_mid", "bbmiddle", "middleband", "midband", "basis", "middle"],
        "bb_low":  ["bb_low", "lowerband", "lower", "lb"],
        "bb_high": ["bb_high", "upperband", "upper", "ub"],
    }
    for canon, candidates in alias.items():
        if canon not in out.columns:
            cand = _col(*candidates)
            if cand:
                out.rename(columns={cand: canon}, inplace=True)

    # If still missing, compute from close
    need_bb = any(n not in out.columns for n in ("bb_mid", "bb_low", "bb_high"))
    if need_bb:
        mid = out["close"].rolling(bb_window, min_periods=bb_window).mean()
        std = out["close"].rolling(bb_window, min_periods=bb_window).std(ddof=0)
        low = mid - bb_k * std
        high = mid + bb_k * std
        if "bb_mid"  not in out.columns: out["bb_mid"]  = mid
        if "bb_low"  not in out.columns: out["bb_low"]  = low
        if "bb_high" not in out.columns: out["bb_high"] = high

    return out
