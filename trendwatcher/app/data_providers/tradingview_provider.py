# app/data_providers/tradingview_provider.py
from __future__ import annotations
import pandas as pd
from .base import BaseProvider
from .yf_provider import YFinanceProvider

class TradingViewTAProvider(BaseProvider):
    """
    Hybrid provider:
      - OHLCV from yfinance (stable for charts/indicators)
      - TradingView technical snapshot via tradingview_ta (unofficial)
    """
    name = "tradingview_ta"

    def __init__(self, screener: str = "america", exchange: str = "NASDAQ"):
        self.screener = screener
        self.exchange = exchange
        self._yf = YFinanceProvider()

        self.last_summary: dict | None = None
        self.last_indicators: dict | None = None
        self.last_error: str | None = None

        self._tv_ok = False
        try:
            from tradingview_ta import TA_Handler, Interval  # noqa
            self.TA_Handler = TA_Handler
            self.Interval = Interval
            self._tv_ok = True
        except Exception as e:
            self.last_error = f"tradingview_ta not available: {e}"

    def _tv_interval(self, interval: str):
        I = getattr(self, "Interval", None)
        if not I:
            return None
        return {
            "1m": I.INTERVAL_1_MINUTE,
            "3m": I.INTERVAL_5_MINUTES,  # fallback (no native 3m)
            "5m": I.INTERVAL_5_MINUTES,
            "15m": I.INTERVAL_15_MINUTES,
            "30m": I.INTERVAL_30_MINUTES,
            "1h": I.INTERVAL_1_HOUR,
            "4h": I.INTERVAL_4_HOURS,
            "1d": I.INTERVAL_1_DAY,
        }.get(interval, I.INTERVAL_1_DAY)

    def _possible_exchanges(self, symbol: str):
        # If user passed EXCHANGE:SYMBOL, honor it
        if ":" in symbol:
            ex, sym = symbol.split(":", 1)
            return [ex], sym
        # Otherwise try a few common US exchanges for equities
        return [self.exchange, "NYSE", "AMEX", "NASDAQ"], symbol

    def fetch(self, symbol: str, interval: str = "1m", lookback: str | None = None) -> pd.DataFrame:
        # 1) candles via yfinance (charts never depend on TV status)
        df = self._yf.fetch(symbol, interval=interval, lookback=lookback)

        # 2) TradingView snapshot (best-effort)
        if self._tv_ok:
            exchanges, sym = self._possible_exchanges(symbol)
            tv_int = self._tv_interval(interval)
            last_err = None
            self.last_summary = None
            self.last_indicators = None

            for ex in dict.fromkeys(exchanges):  # unique order
                try:
                    handler = self.TA_Handler(symbol=sym, screener=self.screener, exchange=ex, interval=tv_int)
                    analysis = handler.get_analysis()  # no timeout kwarg in some versions
                    self.last_summary = analysis.summary
                    self.last_indicators = analysis.indicators
                    self.last_error = None
                    break
                except Exception as e:
                    last_err = str(e)
                    continue
            if self.last_summary is None and last_err:
                self.last_error = last_err

        return df
