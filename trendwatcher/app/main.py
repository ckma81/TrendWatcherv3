# app/main.py
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Tuple


import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytz
import streamlit as st

from indicators.features import add_indicators
from utils.config import DEFAULT_PROVIDER, INTERVALS, REFRESH_SECONDS_BY_INTERVAL
from utils.registry import get_strategies, get_strategy_import_errors
from utils.signals import signal_markers
from utils.charting import price_chart, subchart

# Optional combined panel; we’ll fallback if not present.
try:
    from utils.charting import combined_macd_rsi_panel  # type: ignore
except Exception:  # pragma: no cover
    combined_macd_rsi_panel = None  # type: ignore

# Data providers
from data_providers.yf_provider import YFinanceProvider
from data_providers.tradingview_provider import TradingViewTAProvider
from data_providers.moomoo_provider import MoomooProvider

# Optional hot-reload for strategies
try:
    from utils.registry import reload_strategies_package  # type: ignore
except Exception:  # pragma: no cover
    def reload_strategies_package() -> None:
        pass

# If you’d rather not overlay at all
from plotly.subplots import make_subplots

def macd_rsi_two_rows(plot_df: pd.DataFrame, macd_h: int = 200, rsi_h: int = 160) -> go.Figure:
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.03,
        row_heights=[macd_h, rsi_h], specs=[[{}],[{}]]
    )
    x = plot_df["datetime"]

    if "macd_hist" in plot_df:
        fig.add_bar(x=x, y=plot_df["macd_hist"], name="MACD hist", opacity=0.35, row=1, col=1)
    if "macd" in plot_df:
        fig.add_scatter(x=x, y=plot_df["macd"], mode="lines", name="MACD", row=1, col=1)
    if "macd_signal" in plot_df:
        fig.add_scatter(x=x, y=plot_df["macd_signal"], mode="lines", name="Signal", row=1, col=1)

    if "rsi14" in plot_df:
        fig.add_scatter(x=x, y=plot_df["rsi14"], mode="lines", name="RSI(14)", row=2, col=1)



    # symmetric MACD range
    mm = pd.concat(
        [plot_df.get("macd", pd.Series(dtype=float)).abs(),
         plot_df.get("macd_signal", pd.Series(dtype=float)).abs(),
         plot_df.get("macd_hist", pd.Series(dtype=float)).abs()],
        axis=1
    ).max(axis=1).max()
    mm = float(mm) if pd.notna(mm) and mm > 0 else 1.0
    mm *= 1.15
    fig.update_yaxes(range=[-mm, mm], row=1, col=1, title_text="MACD")
    fig.update_yaxes(range=[0, 100], row=2, col=1, title_text="RSI")

    fig.update_layout(
        height=macd_h + rsi_h + 40,
        hovermode="x unified",
        margin=dict(l=10, r=10, t=26, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0),
    )
    return fig

# --- Ensure MACD & RSI exist on a dataframe (12/26/9 MACD, 14-RSI) ----------
def _ensure_macd_rsi(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    # RSI(14)
    if "rsi14" not in out.columns:
        delta = out["close"].diff()
        gain = delta.clip(lower=0.0)
        loss = -delta.clip(upper=0.0)
        roll = 14
        avg_gain = gain.ewm(alpha=1/roll, adjust=False, min_periods=roll).mean()
        avg_loss = loss.ewm(alpha=1/roll, adjust=False, min_periods=roll).mean()
        rs = avg_gain / avg_loss.replace(0, np.nan)
        out["rsi14"] = 100 - (100 / (1 + rs))

    # MACD (12/26/9, on CLOSE)
    need_macd = any(c not in out.columns for c in ("macd", "macd_signal", "macd_hist"))
    if need_macd:
        ema12 = out["close"].ewm(span=12, adjust=False).mean()
        ema26 = out["close"].ewm(span=26, adjust=False).mean()
        macd = ema12 - ema26
        signal = macd.ewm(span=9, adjust=False).mean()
        hist = macd - signal
        out["macd"] = macd
        out["macd_signal"] = signal
        out["macd_hist"] = hist

    return out


# --- Time window helper to keep tables & markers consistent -------------------
def _in_window(s: pd.Series | pd.DatetimeIndex, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    s = pd.to_datetime(s, errors="coerce")
    return (s >= start) & (s <= end)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers (pairing, overlays, etc.)
# ─────────────────────────────────────────────────────────────────────────────
def _to_scalar_number(val) -> float:
    """Return a float even if val is a 0/1-length Series/array/list/object."""
    if isinstance(val, pd.Series):
        val = val.iloc[0] if len(val) else np.nan
    elif isinstance(val, (np.ndarray, list, tuple)):
        val = val[0] if len(val) else np.nan
    # Coerce anything else to numeric safely
    val = pd.to_numeric(pd.Series([val]), errors="coerce").iloc[0]
    return float(val) if pd.notna(val) else np.nan


def _next_bar_time_and_price(
    df: pd.DataFrame, t: pd.Timestamp, price_col: str
) -> Tuple[pd.Timestamp, float, int]:
    """Return (time, price, row_index) of the first bar at/after timestamp t."""
    i = df["datetime"].searchsorted(t, side="left")
    if i >= len(df):
        return pd.NaT, np.nan, -1
    price_val = _to_scalar_number(df[price_col].iloc[i])
    return df["datetime"].iloc[i], price_val, int(i)


def pair_long_trades_events(
    buys: pd.DataFrame,
    sells: pd.DataFrame,
    df: pd.DataFrame,
    entry_price_col: str = "open",
    exit_price_col: str = "open",
) -> Tuple[pd.DataFrame, int]:
    """
    Create BUY->SELL pairs using time order from separate buy/sell dataframes.
    Prices are taken from the first bar at/after each signal time (default: bar OPEN).
    Returns (pairs_df, open_trades_count).
    """
    if buys.empty and sells.empty:
        cols = ["entry_time", "entry_price", "exit_time", "exit_price", "pnl", "bars"]
        return pd.DataFrame(columns=cols), 0

    ev_b = buys[["datetime"]].assign(side="B")
    ev_s = sells[["datetime"]].assign(side="S")
    events = pd.concat([ev_b, ev_s], ignore_index=True).sort_values("datetime")

    # ensure datetime is tz-naive and sorted in df
    base = df[["datetime", entry_price_col, exit_price_col]].copy().sort_values("datetime")
    base["datetime"] = pd.to_datetime(base["datetime"], errors="coerce")
    try:
        if getattr(base["datetime"].dt, "tz", None) is not None:
            base["datetime"] = base["datetime"].dt.tz_convert(None)
    except Exception:
        pass

    pairs = []
    open_entry_time: pd.Timestamp | None = None

    for _, e in events.iterrows():
        t = pd.to_datetime(e["datetime"], errors="coerce")
        if pd.isna(t):
            continue
        try:
            if getattr(t, "tz", None) is not None:
                t = t.tz_convert(None)
        except Exception:
            pass

        if e["side"] == "B":
            open_entry_time = t
        else:
            if open_entry_time is not None and t > open_entry_time:
                etime, eprice, ei = _next_bar_time_and_price(base, open_entry_time, entry_price_col)
                xtime, xprice, xi = _next_bar_time_and_price(base, t, exit_price_col)
                if ei != -1 and xi != -1 and np.isfinite(eprice) and np.isfinite(xprice):
                    pnl = xprice - eprice
                    bars = max(1, xi - ei)
                    pairs.append((etime, eprice, xtime, xprice, pnl, bars))
                open_entry_time = None

    pairs_df = pd.DataFrame(
        pairs, columns=["entry_time", "entry_price", "exit_time", "exit_price", "pnl", "bars"]
    )
    open_count = 1 if open_entry_time is not None else 0
    return pairs_df, open_count


def macd_rsi_combined_figure(plot_df: pd.DataFrame, height: int = 280) -> go.Figure:
    """
    Overlay MACD (hist, line, signal) with RSI(14) on a *separate right axis*.
    The MACD axis is clamped symmetrically around 0 to avoid auto-scale overlap.
    """
    x = plot_df["datetime"]

    macd = plot_df.get("macd")
    macd_sig = plot_df.get("macd_signal")
    macd_hist = plot_df.get("macd_hist")
    rsi = plot_df.get("rsi14")

    # Robust symmetric range for MACD left axis
    mm = []
    for s in (macd, macd_sig, macd_hist):
        if s is not None:
            ss = pd.to_numeric(s, errors="coerce")
            mm += [ss.abs().max(skipna=True)]
    macd_max = float(pd.Series(mm).max()) if mm else 1.0
    macd_max = 1.15 * macd_max if macd_max > 0 else 1.0  # padding
    y_left_range = [-macd_max, macd_max]

    fig = go.Figure()

    if macd_hist is not None:
        fig.add_bar(
            x=x, y=macd_hist, name="MACD hist",
            opacity=0.35, marker_line_width=0, legendgroup="macd"
        )
    if macd is not None:
        fig.add_scatter(
            x=x, y=macd, mode="lines", name="MACD",
            legendgroup="macd"
        )
    if macd_sig is not None:
        fig.add_scatter(
            x=x, y=macd_sig, mode="lines", name="Signal",
            legendgroup="macd"
        )

    if rsi is not None:
        fig.add_scatter(
            x=x, y=rsi, mode="lines", name="RSI(14)",
            yaxis="y2", legendgroup="rsi"
        )

    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=26, b=10),
        hovermode="x unified",
        bargap=0.0,
        yaxis=dict(
            title="MACD",
            range=y_left_range,
            zeroline=True,
            zerolinewidth=1,
            zerolinecolor="#777",
            showgrid=True,
        ),
        yaxis2=dict(
            title="RSI",
            overlaying="y",
            side="right",
            range=[0, 100],
            showgrid=False,
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0),
        font=dict(size=13),
    )
    return fig


def _pick(df: pd.DataFrame, *cands: str) -> str | None:
    """Tolerant column picker by name fragments (case/sep-insensitive)."""
    import re
    def norm(s: str) -> str:
        return re.sub(r"[^a-z0-9]+", "", str(s).lower())
    lookup = {norm(c): c for c in df.columns}
    for c in cands:
        n = norm(c)
        if n in lookup:
            return lookup[n]
        for k, v in lookup.items():
            if n in k:
                return v
    return None


def _price_at(df: pd.DataFrame, idx, side: str) -> float:
    """
    Fill price helper:
      • If there is a next bar, use its OPEN (no look-ahead into the same bar).
      • Otherwise, use this bar’s CLOSE.
    """
    if hasattr(df.index, "get_loc"):
        loc = df.index.get_loc(idx)
        if isinstance(loc, slice):
            loc = loc.start
    else:
        loc = int(idx) if not isinstance(idx, int) else idx

    nxt = loc + 1
    if nxt < len(df) and "open" in df.columns:
        px = df["open"].iloc[nxt]
        if np.isfinite(px):
            return float(px)
    return float(df["close"].iloc[loc])


def pair_long_trades_from_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Pair BUY→SELL (FIFO, 1-in-1-out) **from a single dataframe** that already
    contains boolean columns: buy_signal, sell_signal.
    """
    req = {"datetime", "close", "buy_signal", "sell_signal"}
    cols_lower = set(map(str.lower, df.columns.astype(str)))
    if df.empty or not req.issubset(cols_lower):
        return pd.DataFrame(columns=["entry_time", "entry_price", "exit_time", "exit_price", "pnl", "bars"])

    buy_idx = df.index[df["buy_signal"]].tolist()
    sell_idx = df.index[df["sell_signal"]].tolist()

    trades = []
    i = j = 0
    open_idx = None
    while i < len(buy_idx) or j < len(sell_idx):
        if open_idx is None:
            if i >= len(buy_idx):
                break
            open_idx = buy_idx[i]
            i += 1
            continue

        while j < len(sell_idx) and sell_idx[j] <= open_idx:
            j += 1
        if j >= len(sell_idx):
            break
        exit_idx = sell_idx[j]
        j += 1

        entry_price = _price_at(df, open_idx, "buy")
        exit_price = _price_at(df, exit_idx, "sell")
        pnl = float(exit_price - entry_price)
        bars = (
            int(df.index.get_loc(exit_idx) - df.index.get_loc(open_idx))
            if hasattr(df.index, "get_loc")
            else np.nan
        )

        trades.append(
            dict(
                entry_time=df.loc[open_idx, "datetime"],
                entry_price=float(entry_price),
                exit_time=df.loc[exit_idx, "datetime"],
                exit_price=float(exit_price),
                pnl=pnl,
                bars=bars,
            )
        )
        open_idx = None

    return pd.DataFrame(trades)


def _to_naive_dt(s, assume_tz: str | None = None) -> pd.Series:
    """Return tz-naive datetimes for display."""
    s = pd.to_datetime(s, errors="coerce")
    try:
        has_tz = getattr(s.dt, "tz", None) is not None
    except Exception:
        has_tz = False

    if has_tz:
        return s.dt.tz_convert(None)
    if assume_tz:
        s = s.dt.tz_localize(assume_tz, nonexistent="shift_forward", ambiguous="NaT")
        return s.dt.tz_convert(None)
    return s


def _strategy_is(obj, name: str) -> bool:
    """Check by human-readable strategy name (avoids importing classes)."""
    return getattr(obj, "name", "").strip().lower() == name.strip().lower()


# ─────────────────────────────────────────────────────────────────────────────
# Page / Sidebar
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(page_title="TrendWatcher", layout="wide")

st.sidebar.title("⚙️ Controls")
symbol = st.sidebar.text_input("Stock / Symbol", value="AAPL", key="symbol")
interval = st.sidebar.selectbox("Interval", INTERVALS, index=0, key="interval_select")

providers = {
    "yfinance": YFinanceProvider(),
    "tradingview_ta": TradingViewTAProvider(screener="america", exchange="NASDAQ"),
    "moomoo": MoomooProvider(),
}
provider_opts = list(providers.keys())
_default = DEFAULT_PROVIDER if DEFAULT_PROVIDER in provider_opts else "yfinance"
provider_name = st.sidebar.selectbox("Provider", provider_opts, index=provider_opts.index(_default))

if st.sidebar.button("↻ Reload strategies"):
    reload_strategies_package()

strategies = get_strategies()
errs = get_strategy_import_errors()
if not strategies:
    st.sidebar.error("No strategies loaded.")
    if errs:
        with st.sidebar.expander("Show import errors"):
            for where, msg in errs:
                st.write(f"**{where}**: {msg}")
    st.stop()
if errs:
    with st.sidebar.expander("Strategy import issues", expanded=False):
        for where, msg in errs:
            st.markdown(f"- **{where}** — {msg}")

strategy_name = st.sidebar.selectbox("Strategy", list(strategies.keys()))
strategy_obj = strategies[strategy_name]
strategy = strategy_obj() if isinstance(strategy_obj, type) else strategy_obj

# Optional per-strategy controls (name check OR attribute presence)
if _strategy_is(strategy, "Bollinger Breakout (filtered)") or all(
    hasattr(strategy, a) for a in ("width_quantile", "atr_mult_stop", "rsi_block_long")
):
    st.sidebar.markdown("#### Bollinger Breakout (filtered) – Params")
    strategy.width_quantile = st.sidebar.slider(
        "Width quantile (volatility gate)", 0.50, 0.90, float(getattr(strategy, "width_quantile", 0.60)), 0.01
    )
    strategy.atr_mult_stop = st.sidebar.slider(
        "ATR stop (× ATR14)", 0.5, 3.0, float(getattr(strategy, "atr_mult_stop", 1.5)), 0.1
    )
    strategy.rsi_block_long = st.sidebar.slider(
        "RSI overbought block (longs)", 55, 90, int(getattr(strategy, "rsi_block_long", 75)), 1
    )

autorefresh = st.sidebar.checkbox("Auto-refresh", value=False)
refresh_sec = st.sidebar.number_input(
    "Refresh seconds", min_value=5, max_value=3600, value=REFRESH_SECONDS_BY_INTERVAL.get(interval, 60), step=5
)
max_bars = st.sidebar.slider("Bars shown", 100, 3000, 600, step=50)
signal_size = st.sidebar.slider("Signal size", 10, 40, 22, step=2)
chart_height = st.sidebar.slider("Chart height (px)", 480, 1200, 760, step=20)

combine_panel = st.sidebar.checkbox("Combine MACD + RSI (one panel)", value=True)

if autorefresh:
    try:
        from streamlit_autorefresh import st_autorefresh  # type: ignore
        st_autorefresh(interval=int(refresh_sec * 1000), limit=None, key="data_refresh")
    except Exception:
        pass

# ─────────────────────────────────────────────────────────────────────────────
# Fetch data
# ─────────────────────────────────────────────────────────────────────────────
df = pd.DataFrame()
err: str | None = None
try:
    df = providers[provider_name].fetch(symbol, interval=interval)

    if provider_name == "tradingview_ta":
        tv = providers[provider_name]
        if getattr(tv, "last_summary", None):
            rec = tv.last_summary.get("RECOMMENDATION", "?")
            b = int(tv.last_summary.get("BUY", 0))
            n = int(tv.last_summary.get("NEUTRAL", 0))
            s = int(tv.last_summary.get("SELL", 0))
            st.sidebar.markdown(f"<small>TV-TA: <b>{rec}</b> — B:{b} N:{n} S:{s}</small>", unsafe_allow_html=True)
        if getattr(tv, "last_error", None):
            st.sidebar.warning(f"TV-TA error: {tv.last_error}")
except Exception as e:
    err = str(e)

if err:
    st.error(f"Provider error: {err}")
if df is None or df.empty:
    st.info("No data returned yet. Try a different symbol/provider/interval.")
    st.stop()

# ─────────────────────────────────────────────────────────────────────────────
# Indicators → Strategy → Signals
# ─────────────────────────────────────────────────────────────────────────────
df = add_indicators(df)        # <- must be before strategy.generate
df = strategy.generate(df)     # strategy adds/uses buy_signal/sell_signal etc.
# Guarantee MACD/RSI are present for the plotting panels
df = _ensure_macd_rsi(df)

# Buy/Sell markers (tolerant to different column namings inside utils.signals)
buys, sells = signal_markers(df)

# ─────────────────────────────────────────────────────────────────────────────
# Plot window (date selector + max bars cap)
# ─────────────────────────────────────────────────────────────────────────────
window_options = ["7D", "6M", "3M", "1M", "15D", "1W", "3D", "1D"]
window_days_map = {
    "7D": 7,
    "6M": 182,  # ~6 months
    "3M": 91,   # ~3 months
    "1M": 30,
    "15D": 15,
    "1W": 7,
    "3D": 3,
    "1D": 1,
}
sel_window = st.sidebar.selectbox("View window", window_options, index=0)

# Compute time range and filter df
end_time = pd.to_datetime(df["datetime"].max(), errors="coerce")
days = window_days_map.get(sel_window, 7)
start_time = end_time - timedelta(days=int(days))

plot_df = df[df["datetime"].between(start_time, end_time)].copy()

# Respect the "Bars shown" cap as a safety (keeps UI snappy on very large ranges)
bars_to_show = max(50, min(int(max_bars), len(plot_df)))
plot_df = plot_df.tail(bars_to_show).copy()
plot_df = _ensure_macd_rsi(plot_df)

fig = make_subplots(
    rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.07,
    row_heights=[0.70, 0.30],
    specs=[[{}], [{"secondary_y": True}]]
)

# Row 1: candlesticks + SMAs
fig.add_trace(
    go.Candlestick(
        x=plot_df["datetime"],
        open=plot_df["open"], high=plot_df["high"],
        low=plot_df["low"], close=plot_df["close"],
        name="Price", increasing_line_color="#22c55e",
        decreasing_line_color="#ef4444", line_width=2.4
    ),
    row=1, col=1
)
for name, color, width in [("sma20", "#3b82f6", 1.8), ("sma50", "#fb7185", 1.6), ("sma200", "#ef4444", 2.0)]:
    if name in plot_df:
        fig.add_trace(
            go.Scatter(x=plot_df["datetime"], y=plot_df[name], mode="lines",
                       name=name.upper(), line=dict(color=color, width=width)),
            row=1, col=1
        )



# Ensure buy/sell markers match visible window precisely
xmin, xmax = plot_df["datetime"].min(), plot_df["datetime"].max()
buys_plot = buys[_in_window(buys["datetime"], xmin, xmax)].copy()
sells_plot = sells[_in_window(sells["datetime"], xmin, xmax)].copy()


# ─────────────────────────────────────────────────────────────────────────────
# Header: big price + ET clock
# ─────────────────────────────────────────────────────────────────────────────
left, right = st.columns([0.7, 0.3])
last_price = float(df["close"].iloc[-1])
prev_price = float(df["close"].iloc[-2]) if len(df) > 1 else last_price
chg = last_price - prev_price
pct = (chg / prev_price * 100.0) if prev_price else 0.0
sign = "+" if chg >= 0 else ""
color = "#10B981" if chg >= 0 else "#EF4444"
with left:
    st.markdown(
        f"""
        <div style="font-size:34px; font-weight:800; line-height:1.15;">
            {symbol}&nbsp;&nbsp;<span style="color:{color};">${last_price:,.2f}</span>
            <span style="font-size:18px; color:{color}; opacity:.9;">{sign}{chg:.2f} ({sign}{pct:.2f}%)</span>
        </div>
        <div style="opacity:.7">{symbol} • {interval} • {provider_name}</div>
        """,
        unsafe_allow_html=True,
    )
with right:
    now_et = datetime.now(pytz.timezone("America/New_York"))
    st.markdown(
        f"<div style='text-align:right; opacity:.85;'>US (New York) time:<br><b>{now_et:%Y-%m-%d %I:%M:%S %p} ET</b></div>",
        unsafe_allow_html=True,
    )

# ─────────────────────────────────────────────────────────────────────────────
# Price chart
# ─────────────────────────────────────────────────────────────────────────────
price_fig = price_chart(
    plot_df,
    title="",
    height=chart_height,
    candle_line_width=2.4,
    legend_pos="bottom",
)

# Add Plotly range selector buttons aligned with the sidebar options
price_fig.update_xaxes(
    rangeselector=dict(
        buttons=[
            dict(count=7, step="day",   stepmode="backward", label="7D"),
            dict(count=6, step="month", stepmode="backward", label="6M"),
            dict(count=3, step="month", stepmode="backward", label="3M"),
            dict(count=1, step="month", stepmode="backward", label="1M"),
            dict(count=15, step="day",  stepmode="backward", label="15D"),
            dict(count=1, step="month", stepmode="backward", label="1W", visible=False),  # 1W≈7D; sidebar has it
            dict(count=3, step="day",   stepmode="backward", label="3D"),
            dict(count=1, step="day",   stepmode="backward", label="1D"),
        ],
        x=0, y=1.12, bgcolor="rgba(32,32,32,0.25)"
    ),
    rangeslider=dict(visible=False),
)


# Buy/Sell markers (use same window)
buys_plot = buys[_in_window(buys["datetime"], plot_df["datetime"].min(), plot_df["datetime"].max())]
sells_plot = sells[_in_window(sells["datetime"], plot_df["datetime"].min(), plot_df["datetime"].max())]

if not buys_plot.empty:
    fig.add_trace(
        go.Scatter(
            x=buys_plot["datetime"], y=(buys_plot["low"] * 0.998 if "low" in buys_plot else None),
            mode="markers", name="Buy",
            marker=dict(symbol="triangle-up", size=signal_size, color="green",
                        line=dict(width=1.2, color="black"))
        ),
        row=1, col=1
    )
if not sells_plot.empty:
    fig.add_trace(
        go.Scatter(
            x=sells_plot["datetime"], y=(sells_plot["high"] * 1.002 if "high" in sells_plot else None),
            mode="markers", name="Sell",
            marker=dict(symbol="triangle-down", size=signal_size, color="red",
                        line=dict(width=1.2, color="black"))
        ),
        row=1, col=1
    )


# ─────────────────────────────────────────────────────────────────────────────
# MACD / RSI panels and Trades table (using visible window)
# ─────────────────────────────────────────────────────────────────────────────
plot_df = df.tail(max_bars).copy()
plot_df = _ensure_macd_rsi(plot_df)

if "macd_hist" in plot_df:
    fig.add_trace(
        go.Bar(x=plot_df["datetime"], y=plot_df["macd_hist"], name="MACD hist", opacity=0.35),
        row=2, col=1, secondary_y=False
    )
if "macd" in plot_df:
    fig.add_trace(
        go.Scatter(x=plot_df["datetime"], y=plot_df["macd"], mode="lines", name="MACD"),
        row=2, col=1, secondary_y=False
    )
if "macd_signal" in plot_df:
    fig.add_trace(
        go.Scatter(x=plot_df["datetime"], y=plot_df["macd_signal"], mode="lines", name="Signal"),
        row=2, col=1, secondary_y=False
    )
if "rsi14" in plot_df:
    fig.add_trace(
        go.Scatter(x=plot_df["datetime"], y=plot_df["rsi14"], mode="lines", name="RSI(14)"),
        row=2, col=1, secondary_y=True
    )

fig.update_yaxes(title_text="MACD", row=2, col=1, secondary_y=False)
fig.update_yaxes(title_text="RSI",  row=2, col=1, secondary_y=True, range=[0, 100], showgrid=False)
fig.update_layout(
    height=chart_height + 260,
    hovermode="x unified",
    margin=dict(l=10, r=10, t=30, b=10),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0),
)
st.plotly_chart(fig, use_container_width=True, theme="streamlit", config={"scrollZoom": True})

# and after you draw the tiny signals panel (if any):

st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)  # ← spacer between panel 2 and 3

if combine_panel:
    macd_rsi_fig = macd_rsi_combined_figure(plot_df, height=280)
    st.plotly_chart(macd_rsi_fig, use_container_width=True, theme="streamlit")
else:
    macd_fig = subchart(plot_df, plot_df.get("macd_hist"), name="MACD hist", height=240, yaxis_title="MACD")
    st.plotly_chart(macd_fig, use_container_width=True, theme="streamlit")

    # spacer between separate MACD and RSI
    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

    rsi_series = plot_df["rsi14"] if "rsi14" in plot_df.columns else None
    rsi_fig = subchart(plot_df, rsi_series, name="RSI(14)", height=220, yaxis_title="RSI")
    st.plotly_chart(rsi_fig, use_container_width=True, theme="streamlit")

# ─────────────────────────────────────────────────────────────────────────────
# Trade pairing + summary from full dataframe (single source of truth)
# ─────────────────────────────────────────────────────────────────────────────
trades = pair_long_trades_from_df(df)
if not trades.empty:
    with st.expander("Trades (BUY→SELL pairs) – full series"):
        tdf2 = trades.copy()
        tdf2["entry_time"] = _to_naive_dt(tdf2["entry_time"], assume_tz="America/New_York")
        tdf2["exit_time"] = _to_naive_dt(tdf2["exit_time"], assume_tz="America/New_York")
        tdf2["pnl"] = tdf2["pnl"].round(4)
        st.dataframe(tdf2, use_container_width=True)

        wins = (tdf2["pnl"] > 0).sum()
        total = len(tdf2)
        cum = float(tdf2["pnl"].sum())
        avg = float(tdf2["pnl"].mean()) if total else 0.0
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Trades", value=total)
        c2.metric("Win rate", value=f"{(wins/total*100):.1f}%" if total else "—")
        c3.metric("Avg P&L", value=f"{avg:+.2f}")
        c4.metric("Total P&L", value=f"{cum:+.2f}")

st.caption(
    "Signals: green = buy, red = sell. Trade pairing is 1-in-1-out (long) with next-bar-open fills. Evaluate before use."
)
