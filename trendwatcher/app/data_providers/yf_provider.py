# app/data_providers/yf_provider.py
from __future__ import annotations
import re
import pandas as pd
import yfinance as yf
from datetime import timezone
from .base import BaseProvider

_YF_INT = {
    "1m": ("1m","7d"),
    "3m": ("2m","30d"),  # yfinance has no 3m; approximate with 2m
    "5m": ("5m","60d"),
    "15m": ("15m","60d"),
    "30m": ("30m","60d"),
    "1h": ("60m","730d"),
    "4h": ("240m","max"),
    "1d": ("1d","max"),
}

def _flatten_cols(cols) -> list[str]:
    if isinstance(cols, pd.MultiIndex):
        out = []
        for tup in cols:
            parts = [str(p) for p in tup if p is not None and str(p) != ""]
            out.append("_".join(parts))
        return out
    return [str(c) for c in cols]

def _pick(df: pd.DataFrame, base: str) -> pd.Series:
    cols = list(df.columns)
    # exact
    for c in cols:
        if c.lower() == base:
            s = df[c]; return s.iloc[:,0] if isinstance(s, pd.DataFrame) else s
    # token/suffix/prefix
    for c in cols:
        lc = c.lower()
        tokens = [t for t in re.split(r"[^a-z0-9]+", lc) if t]
        if base in tokens or lc.startswith(base + "_") or lc.endswith("_" + base):
            s = df[c]; return s.iloc[:,0] if isinstance(s, pd.DataFrame) else s
    # contains
    for c in cols:
        if base in c.lower():
            s = df[c]; return s.iloc[:,0] if isinstance(s, pd.DataFrame) else s
    raise KeyError(f"Could not find column for '{base}' in {cols}")

class YFinanceProvider(BaseProvider):
    name = "yfinance"

    def fetch(self, symbol: str, interval: str = "1m", lookback: str | None = None) -> pd.DataFrame:
        yf_int, period = _YF_INT.get(interval, ("1m","7d"))
        df = yf.download(
            symbol, interval=yf_int, period=period,
            prepost=True, progress=False, auto_adjust=False
        )

        # Empty? Return canonical empty frame
        if df is None or len(df) == 0:
            return pd.DataFrame(columns=["datetime","open","high","low","close","volume"])

        # --- Normalize shape/columns ---
        df = df.copy()
        df.columns = _flatten_cols(df.columns)

        # Always bring index out as the first column and name it 'datetime'
        df = df.reset_index()
        first_col = df.columns[0]
        if first_col != "datetime":
            df = df.rename(columns={first_col: "datetime"})

        # Make datetime tz-aware (UTC)
        if not pd.api.types.is_datetime64_any_dtype(df["datetime"]):
            df["datetime"] = pd.to_datetime(df["datetime"], utc=True, errors="coerce")
        else:
            if getattr(df["datetime"].dt, "tz", None) is None:
                df["datetime"] = df["datetime"].dt.tz_localize(timezone.utc)

        # Pick canonical OHLCV series regardless of suffix/multiindex
        try:
            o = _pick(df, "open").astype(float)
            h = _pick(df, "high").astype(float)
            l = _pick(df, "low").astype(float)
            c = _pick(df, "close").astype(float)
            v = _pick(df, "volume").astype(float)
        except KeyError:
            # If yfinance returned Wide format (e.g., Open_AAPL), the picks above still work;
            # but if something odd happens, return empty canonical schema.
            return pd.DataFrame(columns=["datetime","open","high","low","close","volume"])

        out = pd.DataFrame({
            "datetime": df["datetime"].values,
            "open": o.values,
            "high": h.values,
            "low": l.values,
            "close": c.values,
            "volume": v.values,
        })
        return out
