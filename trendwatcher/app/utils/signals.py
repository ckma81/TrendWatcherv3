from __future__ import annotations
import re
from turtle import st
import numpy as np
import pandas as pd

# ---------- name + column helpers ----------
def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(s).lower())

def _pick_col(df: pd.DataFrame, *candidates: str) -> str | None:
    nmap = {_norm(c): c for c in df.columns}
    for want in candidates:
        w = _norm(want)
        if w in nmap:
            return nmap[w]
        for n, orig in nmap.items():
            if w in n:
                return orig
    return None

def _ensure_datetime(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "datetime" in out.columns:
        s = pd.to_datetime(out["datetime"], errors="coerce")
        try:
            out["datetime"] = s.dt.tz_localize(None)
        except Exception:
            out["datetime"] = s
        return out

    for nm in ("datetime", "date", "time", "timestamp"):
        col = _pick_col(out, nm)
        if col:
            s = pd.to_datetime(out[col], errors="coerce")
            out["datetime"] = s
            return out

    if isinstance(out.index, pd.DatetimeIndex):
        idx = out.index.tz_convert(None) if out.index.tz is not None else out.index
        out["datetime"] = idx
        return out

    out["datetime"] = pd.to_datetime(range(len(out)), unit="s", origin="unix")
    return out

def _ensure_ohlc(df: pd.DataFrame) -> pd.DataFrame:
    out = _ensure_datetime(df).copy()
    for nm in ("open", "high", "low", "close"):
        col = _pick_col(out, nm)
        if col:
            out[nm] = pd.to_numeric(out[col], errors="coerce").to_numpy(dtype="float64")
        else:
            out[nm] = np.nan
    return out

# ---------- main API ----------
def signal_markers(
    df: pd.DataFrame,
    *,
    price_fallback: str = "close",
    min_bars_between: int = 8,          # throttle adjacent markers
    min_price_move: float | None = None # e.g., 0.001 = 0.1% vs last same-side marker
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Return (buys, sells) as DataFrames with SAME index as df and columns:
      datetime, open, high, low, close, price, y
    Detection order:
      1) explicit booleans: buy_signal/buy/long..., sell_signal/sell/short...
      2) numeric 'signal' (±1)
      3) 'position' (±1/0) -> events from diffs
    """
    if df is None or df.empty:
        return pd.DataFrame(), pd.DataFrame()

    base = _ensure_ohlc(df)
    idx = base.index

    # --------- detect BUY ----------
    buy = None
    for nm in ("buy_signal","buy","long_signal","long","entry_long","go_long"):
        col = _pick_col(df, nm)
        if col is not None:
            s = pd.Series(df[col], index=idx)
            buy = s.astype(bool)
            break

    # --------- detect SELL ----------
    sell = None
    for nm in ("sell_signal","sell","short_signal","short","exit_long","entry_short","go_short"):
        col = _pick_col(df, nm)
        if col is not None:
            s = pd.Series(df[col], index=idx)
            sell = s.astype(bool)
            break

    # --------- infer from 'signal' ±1 ----------
    if buy is None or sell is None:
        sig_col = _pick_col(df, "signal")
        if sig_col is not None:
            sig = pd.to_numeric(df[sig_col], errors="coerce")
            if buy is None:  buy  = (sig > 0)
            if sell is None: sell = (sig < 0)

    # --------- infer from 'position' diffs ----------
    if buy is None or sell is None:
        pos_col = _pick_col(df, "position", "pos", "exposure")
        if pos_col is not None:
            pos = pd.to_numeric(df[pos_col], errors="coerce").fillna(0)
            d = pos.diff().fillna(0)
            if buy is None:  buy  = d > 0
            if sell is None: sell = d < 0

    # fallbacks
    if buy is None:  buy  = pd.Series(False, index=idx)
    if sell is None: sell = pd.Series(False, index=idx)

    buy = buy.astype(bool).fillna(False)
    sell = sell.astype(bool).fillna(False)

    # --------- throttling helpers ----------
    def _throttle(mask: pd.Series, n: int) -> pd.Series:
        if n is None or n <= 1:
            return mask
        on = np.flatnonzero(mask.values)
        keep = []
        last = -10**9
        for i in on:
            if i - last >= n:
                keep.append(i)
                last = i
        out = pd.Series(False, index=mask.index)
        if keep:
            out.iloc[keep] = True
        return out

    def _min_move_filter(mask: pd.Series, price: pd.Series, tol: float) -> pd.Series:
        if tol is None or tol <= 0:
            return mask
        on = np.flatnonzero(mask.values)
        keep = []
        last_i = None
        last_p = None
        for i in on:
            p = price.iloc[i]
            if last_i is None:
                keep.append(i); last_i = i; last_p = p
                continue
            if not np.isfinite(p) or not np.isfinite(last_p):
                keep.append(i); last_i = i; last_p = p
                continue
            if abs(p - last_p) / last_p >= tol:
                keep.append(i); last_i = i; last_p = p
        out = pd.Series(False, index=mask.index)
        if keep:
            out.iloc[keep] = True
        return out

    price_col = _pick_col(base, price_fallback) or price_fallback
    price = pd.to_numeric(df.get(price_col, base["close"]), errors="coerce")

    # apply throttles
    buy  = _throttle(buy,  min_bars_between)
    sell = _throttle(sell, min_bars_between)
    buy  = _min_move_filter(buy,  price, min_price_move)
    sell = _min_move_filter(sell, price, min_price_move)

    # --------- build compact frames (keep original index) ----------
    buys = base.loc[buy.values].copy()
    sells = base.loc[sell.values].copy()

    buys["price"] = price.loc[buys.index].values
    sells["price"] = price.loc[sells.index].values

    # y position for markers (below lows / above highs)
    if "low" in buys.columns and buys["low"].notna().any():
        buys["y"] = buys["low"] * 0.998
    else:
        buys["y"] = buys["price"] * 0.998

    if "high" in sells.columns and sells["high"].notna().any():
        sells["y"] = sells["high"] * 1.002
    else:
        sells["y"] = sells["price"] * 1.002

    return buys, sells

