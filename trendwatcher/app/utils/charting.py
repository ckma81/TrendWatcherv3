# app/utils/charting.py
from __future__ import annotations
import re, numpy as np, pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pandas.api.types import is_numeric_dtype

def _dt_series(df: pd.DataFrame) -> pd.Series:
    """
    Return a tz-naive datetime Series for plotting, with no dependency on
    optional helpers. Works with 'datetime' column, a DatetimeIndex, or
    falls back to a synthetic timeline.
    """
    # If you still have _get_datetime_series/_datetime_series defined,
    # try them first (silently ignore if they don't exist).
    try:  # _get_datetime_series may exist in some versions
        return _get_datetime_series(df)  # type: ignore[name-defined]
    except Exception:
        pass
    try:  # _datetime_series may exist in other versions
        return _datetime_series(df)  # type: ignore[name-defined]
    except Exception:
        pass

    # Otherwise, build it ourselves
    if "datetime" in df.columns:
        s = pd.to_datetime(df["datetime"], errors="coerce")
        # strip tz if present
        try:
            return s.dt.tz_localize(None) if getattr(s.dt, "tz", None) else s
        except Exception:
            return s
    if isinstance(df.index, pd.DatetimeIndex):
        return df.index.tz_convert(None) if df.index.tz is not None else df.index

    # last resort: synthetic monotonic timestamps (prevents crashes)
    return pd.to_datetime(range(len(df)), unit="s", origin="unix")

def _get_datetime_series(df: pd.DataFrame) -> pd.Series:
    """
    Return a tz-naive pandas datetime Series for plotting.

    Tries columns named like: 'datetime' / 'date' / 'time' / 'timestamp'
    (including variants such as 'foo_datetime' or 'timestamp_ms'), then
    falls back to a DatetimeIndex, then a synthetic timeline.
    """
    if df is None or len(df) == 0:
        return pd.Series([], dtype="datetime64[ns]")

    candidates = ("datetime", "date", "time", "timestamp")
    cols = list(df.columns)

    # 1) scan columns that look like datetime
    for cand in candidates:
        for c in cols:
            lc = str(c).lower()
            if lc == cand or lc.endswith("_" + cand) or cand in re.split(r"[^a-z0-9]+", lc):
                s = df[c]
                # numeric epoch? auto-pick unit
                if np.issubdtype(s.dtype, np.number):
                    vals = pd.to_numeric(s, errors="coerce")
                    med = np.nanmedian(np.abs(vals))
                    unit = "ms" if (pd.notna(med) and med > 1e11) else "s"
                    dt = pd.to_datetime(vals, unit=unit, errors="coerce")
                else:
                    dt = pd.to_datetime(s, errors="coerce")
                # if any valid timestamps, use them
                if dt.notna().any():
                    return dt.dt.tz_localize(None) if getattr(dt.dt, "tz", None) else dt

    # 2) DatetimeIndex?
    if isinstance(df.index, pd.DatetimeIndex):
        idx = df.index.tz_convert(None) if df.index.tz is not None else df.index
        return pd.Series(idx, index=df.index)

    # 3) last resort: synthetic monotonic timestamps to avoid crashes
    return pd.to_datetime(range(len(df)), unit="s", origin="unix")


# -------- fuzzy helpers --------
def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(s).lower())

def _find_col(cols: list[str], target: str) -> str | None:
    """Robustly match things like 'sma20' <-> 'SMA_20' / 'ma-20' / 'sma_020'."""
    n_target = _norm(target)
    # 1) exact normalized match
    for c in cols:
        if _norm(c) == n_target:
            return c
    # 2) contain / prefix / suffix
    for c in cols:
        n = _norm(c)
        if n_target in n or n.startswith(n_target) or n.endswith(n_target):
            return c
    return None

def _series(df: pd.DataFrame, name: str) -> pd.Series:
    col = _find_col(list(df.columns), name)
    if col is None:
        raise KeyError(f"Column '{name}' not in DataFrame")
    s = df[col]
    return s.iloc[:, 0] if isinstance(s, pd.DataFrame) else s

def _datetime_series(df: pd.DataFrame) -> pd.Series:
    # prefer columns, else DatetimeIndex, else synthetic
    for cand in ("datetime", "date", "time", "timestamp"):
        col = _find_col(list(df.columns), cand)
        if col:
            s = df[col]
            if is_numeric_dtype(s):
                vals = pd.to_numeric(s, errors="coerce")
                med = np.nanmedian(np.abs(vals))
                unit = "ms" if (pd.notna(med) and med > 1e11) else "s"
                dt = pd.to_datetime(vals, unit=unit, errors="coerce")
            else:
                dt = pd.to_datetime(s, errors="coerce")
            if dt.notna().any():
                try:
                    return dt.dt.tz_localize(None)
                except Exception:
                    return dt
    if isinstance(df.index, pd.DatetimeIndex):
        idx = df.index.tz_convert(None) if df.index.tz is not None else df.index
        return pd.Series(idx, index=df.index)
    return pd.to_datetime(range(len(df)), unit="s", origin="unix")

def _find_ma_col(cols: list[str], window: int) -> tuple[str | None, str]:
    """
    Return (colname, label) for first matching SMA/EMA/MA of given window.
    Preference: SMA -> EMA -> MA. Label is 'SMA20' / 'EMA20' / 'MA20'.
    """
    pref = [("sma", f"SMA{window}"), ("ema", f"EMA{window}"), ("ma", f"MA{window}")]
    ncols = [(c, _norm(c)) for c in cols]
    for base, label in pref:
        tgt = f"{base}{window}"
        for c, n in ncols:
            if tgt in n:
                return c, label
    return None, ""

def combined_macd_rsi_panel(
    df: pd.DataFrame,
    macd_hist: pd.Series | None,
    rsi: pd.Series | None,
    title: str = "MACD & RSI",
    height: int = 300,
    macd_color: str = "#8B5CF6",          # violet
    rsi_color: str = "#60A5FA",           # blue
    threshold_color: str = "rgba(255,255,255,0.35)",
) -> go.Figure:
    """
    Overlay MACD histogram (primary y) with RSI (secondary y in 0..100) in a
    single panel. Safe if any series is None.
    """
    x = _get_datetime_series(df)

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.update_layout(
        height=height,
        hovermode="x unified",
        margin=dict(l=10, r=10, t=30, b=10),
        font=dict(size=13),
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        title=dict(text=title, x=0, xanchor="left"),
    )

    fig.update_layout(
        height=height,
        hovermode="x unified",
        margin=dict(l=12, r=12, t=22, b=58),  # extra bottom padding
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0),
        yaxis=dict(title="MACD"),
        yaxis2=dict(title="RSI", overlaying="y", side="right", range=[0, 100], showgrid=False),
    )
    return fig

    # MACD histogram (primary y)
    if macd_hist is not None:
        fig.add_trace(
            go.Bar(x=x, y=macd_hist, name="MACD Hist", marker=dict(color=macd_color), opacity=0.55),
            secondary_y=False,
        )
        # zero line for MACD
        fig.add_hline(y=0, line_color=threshold_color, line_width=1, line_dash="dot", secondary_y=False)

    # RSI (secondary y)
    if rsi is not None:
        fig.add_trace(
            go.Scatter(x=x, y=rsi, name="RSI(14)", mode="lines", line=dict(width=2, color=rsi_color)),
            secondary_y=True,
        )
        # RSI lines
        for y in (30, 50, 70):
            fig.add_hline(y=y, line_color=threshold_color, line_width=1, line_dash="dot", secondary_y=True)
        fig.update_yaxes(range=[0, 100], secondary_y=True)

    # Axis labels
    fig.update_yaxes(title_text="MACD", secondary_y=False)
    fig.update_yaxes(title_text="RSI",  secondary_y=True)
    return fig

# -------- public API --------
def price_chart(
    df: pd.DataFrame,
    title: str = "",
    height: int = 720,
    candle_line_width: float = 2.2,
    legend_pos: str = "top-left",
    center: bool = True,
    pad_frac: float = 0.10,
    y_window_bars: int | None = None,
    robust_y: bool = True,
    q_trim_each_side: float = 0.01,
    shade_after_hours: bool = True,
    session_tz: str = "America/New_York",
    rth_start: str = "09:30",
    rth_end: str = "16:00",
    shade_color: str = "rgba(255,255,255,0.06)",
    moon_icon: bool = True,
    moon_y: float = 0.96,
    moon_size: int = 12,
    show_last_price: bool = True,
) -> go.Figure:
    x = _datetime_series(df)
    o = _series(df, "open"); h = _series(df, "high")
    l = _series(df, "low");  c = _series(df, "close")

    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=x, open=o, high=h, low=l, close=c, name="Price",
        increasing=dict(line=dict(width=candle_line_width)),
        decreasing=dict(line=dict(width=candle_line_width)),
        whiskerwidth=0.65, opacity=0.98,
    ))

    # Moving averages: detect any SMA/EMA/MA 20/50/200
    for w in (20, 50, 200):
        col, label = _find_ma_col(list(df.columns), w)
        if col:
            fig.add_trace(go.Scatter(x=x, y=pd.to_numeric(df[col], errors="coerce"),
                                     name=label, mode="lines"))

    # Title/legend/layout
    title_args = dict(text=title, x=0.0, xanchor="left", y=0.995, yanchor="top")
    legend_args = dict(orientation="h", font=dict(size=12))
    top_margin, bottom_margin = 80, 12
    if legend_pos == "top-left":
        legend_args.update(dict(yanchor="top", y=0.955, xanchor="left", x=0.0))
    elif legend_pos == "bottom":
        legend_args.update(dict(yanchor="bottom", y=0.01, xanchor="left", x=0.0)); bottom_margin = 40
    elif legend_pos == "hidden":
        legend_args = None

    fig.update_layout(
        title=title_args, height=height,
        xaxis_title="Date", yaxis_title="Price",
        xaxis_rangeslider_visible=True,
        hovermode="x unified", hoverlabel=dict(font_size=14),
        margin=dict(l=10, r=10, t=top_margin, b=bottom_margin),
        font=dict(size=14),
        showlegend=(legend_args is not None), legend=legend_args,
    )
    fig.update_xaxes(showspikes=True, spikemode="across", spikesnap="cursor", spikethickness=1)
    fig.update_yaxes(showspikes=True, spikemode="across", spikethickness=1)

    # Center / robust Y
    if len(x) > 0:
        xs = pd.Series(pd.to_datetime(x)).sort_values()
        xmin, xmax = xs.iloc[0], xs.iloc[-1]
        step = xs.diff().median()
        if pd.isna(step) or step == pd.Timedelta(0):
            step = (xmax - xmin) / max(len(xs) - 1, 1) if len(xs) > 1 else pd.Timedelta(minutes=1)
        span = (xmax - xmin) if (xmax != xmin) else step
        xpad = max(span * pad_frac, step * 3)
        if center:
            fig.update_xaxes(range=[xmin - xpad, xmax + xpad])

        scope = df if not y_window_bars else df.tail(int(y_window_bars))
        lows  = pd.to_numeric(_series(scope, "low"), errors="coerce")
        highs = pd.to_numeric(_series(scope, "high"), errors="coerce")
        if robust_y and len(scope) > 0:
            y_min = float(lows.quantile(q_trim_each_side))
            y_max = float(highs.quantile(1.0 - q_trim_each_side))
        else:
            y_min, y_max = float(lows.min()), float(highs.max())
        if not (np.isnan(y_min) or np.isnan(y_max)):
            y_span = max(y_max - y_min, 1e-9)
            y_pad = y_span * pad_frac
            fig.update_yaxes(range=[y_min - y_pad, y_max + y_pad])

    # After-hours shading (safe)
    if shade_after_hours and len(x) > 0:
        idx_axis = pd.DatetimeIndex(pd.to_datetime(x))
        try:
            idx_local = idx_axis.tz_convert(session_tz) if idx_axis.tz is not None else idx_axis.tz_localize(session_tz)
        except Exception:
            idx_local = idx_axis  # fallback, don’t crash

        step = pd.Series(idx_local).diff().median()
        if pd.isna(step) or step == pd.Timedelta(0):
            step = pd.Timedelta(minutes=1)
        mid_local = idx_local - (step / 2)

        start_min = int(rth_start[:2]) * 60 + int(rth_start[-2:])
        end_min   = int(rth_end[:2])   * 60 + int(rth_end[-2:])
        weekday   = (mid_local.weekday.values < 5)
        mins      = mid_local.hour.values * 60 + mid_local.minute.values
        in_rth    = (weekday) & (mins >= start_min) & (mins < end_min)
        ah        = (~in_rth).astype(bool)

        if ah.any():
            cur, s_idx, segments = False, 0, []
            for i, v in enumerate(ah):
                if v and not cur:
                    cur, s_idx = True, i
                elif not v and cur:
                    cur = False; segments.append((s_idx, i - 1))
            if cur: segments.append((s_idx, len(ah) - 1))
            for si, ei in segments:
                x0 = idx_axis[si]; x1 = idx_axis[ei] + step
                fig.add_vrect(x0=x0, x1=x1, fillcolor=shade_color, line_width=0, layer="below")
                if moon_icon:
                    xm = x0 + (x1 - x0) / 2
                    fig.add_annotation(x=xm, y=moon_y, yref="paper", text="🌙",
                                       showarrow=False, font=dict(size=moon_size), opacity=0.6)

    if show_last_price and len(c) > 0:
        last_y = float(pd.to_numeric(c.iloc[-1], errors="coerce"))
        if np.isfinite(last_y):
            fig.add_hline(y=last_y, line_width=1, line_dash="dot", opacity=0.6)
            fig.add_annotation(xref="paper", x=1.0, xanchor="left",
                               y=last_y, yref="y", text=f"{last_y:,.2f}",
                               showarrow=False, bgcolor="rgba(0,0,0,0.6)",
                               bordercolor="rgba(255,255,255,0.25)", font=dict(size=12))
    return fig

def subchart(
    df,
    series,
    name: str = "",
    height: int = 240,
    yaxis_title: str | None = None,
) -> go.Figure:
    """
    A safe 'mini' chart with generous margins so stacked figures never overlap.
    """
    fig = go.Figure()

    # Fallback if series is None/empty
    if series is None or getattr(series, "empty", False):
        fig.add_scatter(x=df["datetime"], y=[None] * len(df), mode="lines", name=name or "—")
    else:
        fig.add_scatter(x=df["datetime"], y=series, mode="lines", name=name or "value")

    fig.update_layout(
        height=height,
        hovermode="x unified",
        showlegend=False,
        # ↑ hides legends in small panels to save vertical space
        margin=dict(l=12, r=12, t=18, b=54),  # ← extra bottom padding matters
        xaxis=dict(
            title=None,
            showgrid=False,
            zeroline=False,
            ticklen=6,
        ),
        yaxis=dict(
            title=(yaxis_title or name or None),
            showgrid=True,
            zeroline=False,
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig

    # add optional horizontal reference/close lines
    if thresholds:
        for t in thresholds:
            fig.add_hline(
                y=t,
                line_dash="dot",
                line_width=1,
                line_color=threshold_color,
            )

    fig.update_layout(
        hovermode="x unified",
        height=height,
        margin=dict(l=10, r=10, t=30, b=10),
        font=dict(size=13),
    )
    return fig

# app/utils/charting.py  (append this near your other helpers)
import numpy as np
import pandas as pd
import plotly.graph_objects as go

def macd_rsi_panel(df: pd.DataFrame, height: int = 260) -> go.Figure:
    """One panel: MACD histogram/lines + RSI(14) on a secondary y-axis."""
    # falls back gracefully if any column is missing
    def _dt(d):
        if "datetime" in d.columns:
            return pd.to_datetime(d["datetime"], errors="coerce")
        if isinstance(d.index, pd.DatetimeIndex):
            return d.index
        return pd.to_datetime(range(len(d)), unit="s", origin="unix")

    x = _dt(df)
    fig = go.Figure()

    if "macd_hist" in df.columns:
        fig.add_bar(x=x, y=df["macd_hist"], name="MACD hist", opacity=0.55)

    if "macd" in df.columns:
        fig.add_scatter(x=x, y=df["macd"], name="MACD", mode="lines")
    if "macd_signal" in df.columns:
        fig.add_scatter(x=x, y=df["macd_signal"], name="Signal", mode="lines")

    if "rsi14" in df.columns:
        fig.add_scatter(
            x=x, y=df["rsi14"], name="RSI(14)", mode="lines",
            yaxis="y2"
        )
        fig.update_layout(
            yaxis2=dict(overlaying='y', side='right', range=[0, 100], showgrid=False, title="RSI"),
        )

    fig.update_layout(
        hovermode="x unified",
        height=height,
        margin=dict(l=10, r=10, t=30, b=10),
        font=dict(size=13),
        barmode="overlay",
    )
    return fig