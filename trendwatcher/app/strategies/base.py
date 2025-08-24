from __future__ import annotations
import re
import numpy as np
import pandas as pd

__all__ = ["Strategy", "as_series", "ensure_ohlc", "_to_signal_df"]

class Strategy:
    name: str = "Strategy"
    def generate(self, df: pd.DataFrame) -> pd.DataFrame:  # override in subclasses
        raise NotImplementedError

# ----- tolerant column utilities -----
def _find_col(cols: list[str], target: str) -> str | None:
    t = target.lower()
    for c in cols:
        if str(c).lower() == t:
            return c
    for c in cols:
        lc = str(c).lower()
        tokens = [tok for tok in re.split(r"[^a-z0-9]+", lc) if tok]
        if t in tokens or lc.startswith(t + "_") or lc.endswith("_" + t):
            return c
    for c in cols:
        if t in str(c).lower():
            return c
    return None

def as_series(df: pd.DataFrame, name: str) -> pd.Series:
    col = _find_col(list(df.columns), name)
    if col is None:
        raise KeyError(f"Column '{name}' not in DataFrame")
    s = df[col]
    return s.iloc[:, 0] if isinstance(s, pd.DataFrame) else s

def _to_num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")

def ensure_ohlc(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    if "datetime" not in out.columns:
        for nm in ("datetime", "date", "time", "timestamp"):
            c = _find_col(list(out.columns), nm)
            if c:
                out["datetime"] = pd.to_datetime(out[c], errors="coerce")
                break
        else:
            if isinstance(out.index, pd.DatetimeIndex):
                out["datetime"] = out.index.tz_convert(None) if out.index.tz is not None else out.index
    try:
        out["open"]  = _to_num(as_series(out, "open")).to_numpy(dtype="float64")
    except KeyError:
        out["open"] = np.nan
    try:
        out["high"]  = _to_num(as_series(out, "high")).to_numpy(dtype="float64")
    except KeyError:
        out["high"] = np.nan
    try:
        out["low"]   = _to_num(as_series(out, "low")).to_numpy(dtype="float64")
    except KeyError:
        out["low"] = np.nan
    try:
        close = as_series(out, "close")
    except KeyError:
        try:
            close = as_series(out, "adj_close")
        except KeyError:
            close = as_series(out, "adjclose")
    out["close"] = _to_num(close).to_numpy(dtype="float64")
    return out

# ----- NEW: helper many strategies import -----
def _to_signal_df(
    df: pd.DataFrame,
    flag: str | pd.Series | list | np.ndarray,
    *,
    price_col: str | None = None,
    keep_cols: tuple[str, ...] = ("datetime", "open", "high", "low", "close"),
    signal_name: str = "signal",
) -> pd.DataFrame:
    if isinstance(flag, str):
        if flag not in df.columns:
            raise KeyError(f"Flag column '{flag}' not found")
        mask = pd.Series(df[flag], index=df.index).astype(bool)
    else:
        mask = pd.Series(flag, index=df.index).astype(bool)

    out = ensure_ohlc(df).loc[mask, list(keep_cols)].copy()
    out[signal_name] = True

    if price_col:
        try:
            out["price"] = as_series(df, price_col).loc[out.index].values
        except KeyError:
            out["price"] = out["close"]
    else:
        out["price"] = out["close"]
    return out

def _to_signal_df(
    df: pd.DataFrame,
    flag: str | pd.Series | list | np.ndarray,
    *,
    price_col: str | None = None,
    keep_cols: tuple[str, ...] = ("datetime", "open", "high", "low", "close"),
    signal_name: str = "signal",
) -> pd.DataFrame:
    """
    Attach trading signals to the FULL dataframe instead of filtering rows.

    - If `flag` is a boolean vector, we treat it as a 0/1 "position".
    - If numeric, we coerce to {-1, 0, 1} and also treat it as "position".
    - We derive discrete events:
        buy_signal  when position increases (diff > 0)
        sell_signal when position decreases (diff < 0)

    Returns: original df with columns:
        datetime, open, high, low, close, <signal_name>, position, buy_signal, sell_signal, price
    """
    out = ensure_ohlc(df).copy()

    # Build a Series aligned to df.index
    if isinstance(flag, str):
        if flag not in df.columns:
            raise KeyError(f"Flag column '{flag}' not found")
        sig_raw = pd.Series(df[flag], index=df.index)
    else:
        sig_raw = pd.Series(flag, index=df.index)

    # Normalize to a state/position in {-1,0,1}
    if sig_raw.dtype == bool:
        pos = sig_raw.astype(int)  # 0/1
    else:
        pos = pd.to_numeric(sig_raw, errors="coerce").fillna(0.0)
        pos = np.sign(pos).astype(int)  # -> -1/0/1

    out[signal_name] = pos
    out["position"] = pos

    # Discrete entries/exits
    dpos = pos.diff().fillna(0)
    out["buy_signal"] = dpos > 0
    out["sell_signal"] = dpos < 0

    # Optional price column for markers
    if price_col:
        try:
            out["price"] = as_series(df, price_col)
        except KeyError:
            out["price"] = out["close"]
    else:
        out["price"] = out["close"]

    # Ensure canonical OHLC columns still exist (keep_cols retained by ensure_ohlc)
    return out

# --- put this in app/strategies/base.py, replacing your current _to_signal_df ---
def _to_signal_df(
    df: pd.DataFrame,
    flag: str | pd.Series | list | np.ndarray,
    *,
    price_col: str | None = None,
    signal_name: str = "signal",
) -> pd.DataFrame:
    """
    Attach signals to the FULL df.

    - Interprets `flag` as desired position in {-1,0,1} (bool -> 0/1).
    - Emits discrete events when position changes:
        buy_signal  when position increases (diff > 0)
        sell_signal when position decreases (diff < 0)
    """
    out = ensure_ohlc(df).copy()

    if isinstance(flag, str):
        if flag not in df.columns:
            raise KeyError(f"Flag column '{flag}' not found")
        sig_raw = pd.Series(df[flag], index=df.index)
    else:
        sig_raw = pd.Series(flag, index=df.index)

    if sig_raw.dtype == bool:
        pos = sig_raw.astype(int)              # 0/1
    else:
        pos = pd.to_numeric(sig_raw, errors="coerce").fillna(0.0)
        pos = np.sign(pos).astype(int)         # -> -1/0/1

    out[signal_name] = pos
    out["position"] = pos

    dpos = pos.diff().fillna(0)
    out["buy_signal"]  = (dpos > 0)
    out["sell_signal"] = (dpos < 0)

    if price_col:
        try:
            out["price"] = as_series(df, price_col)
        except KeyError:
            out["price"] = out["close"]
    else:
        out["price"] = out["close"]

    return out
