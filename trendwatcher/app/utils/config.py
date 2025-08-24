# utils/config.py

# --- Intervals shown in the sidebar (exactly as you requested)
INTERVALS = ["1m", "5m", "15m", "1d", "3d", "1wk", "1mo", "1y"]

# Default provider (already used by main.py)
DEFAULT_PROVIDER = "yfinance"

# Optional: tune your defaults per interval for autorefresh
REFRESH_SECONDS_BY_INTERVAL = {
    "1m": 30,
    "5m": 60,
    "15m": 120,
    "1d": 600,
    "3d": 600,
    "1wk": 900,
    "1mo": 900,
    "1y": 1800,
}

# --- Provider mappings
# "provider" -> what the upstream API accepts
# "resample" -> how we post-aggregate OHLC if that interval isn't native
INTERVAL_PROVIDER_MAPS = {
    "yfinance": {
        "provider": {
            "1m": "1m",
            "5m": "5m",
            "15m": "15m",
            "1d": "1d",
            "3d": "1d",      # fetch 1d then resample -> 3D
            "1wk": "1wk",
            "1mo": "1mo",
            "1y": "1mo",     # fetch 1mo then resample -> 1Y
        },
        "resample": {
            "3d": "3D",
            "1y": "Y",
        },
    },
    "tradingview_ta": {
        "provider": {
            "1m": "1m",
            "5m": "5m",
            "15m": "15m",
            "1d": "1D",
            "3d": "1D",      # resample to 3D
            "1wk": "1W",
            "1mo": "1M",
            "1y": "1M",      # resample to 1Y
        },
        "resample": {
            "3d": "3D",
            "1y": "Y",
        },
    },
    "moomoo": {
        "provider": {
            "1m": "1m",
            "5m": "5m",
            "15m": "15m",
            "1d": "1d",
            "3d": "1d",      # resample to 3D
            "1wk": "1wk",
            "1mo": "1mo",
            "1y": "1mo",     # resample to 1Y
        },
        "resample": {
            "3d": "3D",
            "1y": "Y",
        },
    },
}
