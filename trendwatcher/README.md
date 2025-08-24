# TrendWatcher (Streamlit)

A lightweight Python 3.12/3.13 app that runs alongside TradingView or moomoo to:
- Search tickers
- Stream/refresh live & historical data
- Show candlestick charts + indicators (MACD, RSI, MAs, BB)
- Render buy/sell signals
- Run AI-inspired strategy presets

## Quick start

```bash
# 1) create venv
py -3.12 -m venv .venv  # or: py -3.13 -m venv .venv
.venv\Scripts\activate

# 2) install core deps
pip install -r requirements.txt

# (optional) provider-specific deps
# pip install -r extras-providers.txt

# 3) run
streamlit run app/main.py
```

On first run, choose **Provider: yfinance** (no API keys needed; minute data is delayed). 
Later, switch to **moomoo** (needs OpenD) or **TradingView** (community libs) for faster feeds.

## Notes on data sources

- **moomoo OpenAPI** is official. You must run **OpenD** locally, then use the `moomoo-api` Python SDK to request data & place orders.
- **TradingView** libraries like `tradingview_ta` (technicals) and forks of `tvdatafeed` (price) are **unofficial** and may break with site changes.
- For exchange-grade streaming, consider paid APIs like Finnhub/Polygon.

## Strategy presets

The app ships 5 pluggable strategies: Trend Pullback, Mean-Reversion (Uptrend), Breakout, Momentum, Defensive Trim. 
Signals appear as green (buy) / red (sell) markers. Toggle in the sidebar.

## Project layout

```
app/
  main.py
  data_providers/
    base.py  yf_provider.py  moomoo_provider.py  tradingview_provider.py
  indicators/features.py
  strategies/
    base.py  trend_pullback.py  mean_reversion.py  breakout.py  momentum.py  defensive_trim.py
  utils/
    charting.py  signals.py  registry.py  config.py
scripts/
  bootstrap.py  # re-create this scaffold if needed
```

## Legal / TOS

Use official APIs and comply with terms of service. Unofficial TradingView scrapers can violate TOS — use at your own risk.
