"""Skeleton moomoo OpenAPI price provider.

Requires:
  - moomoo OpenD running locally (see vendor docs)
  - `pip install moomoo-api`
  - logged-in account & proper permissions

This provider only includes a stub fetch to avoid import errors if moomoo is not installed.
Fill in with your OpenAPI calls when ready.
"""
from __future__ import annotations
from .base import BaseProvider
import pandas as pd

class MoomooProvider(BaseProvider):
    name = "moomoo"
    def __init__(self):
        try:
            import moomoo  # noqa: F401
            self._available = True
        except Exception:
            self._available = False

    def fetch(self, symbol: str, interval: str = "1m", lookback: str | None = None) -> pd.DataFrame:
        if not self._available:
            raise RuntimeError("moomoo-api not installed or OpenD not running. See README.")
        # TODO: Implement: login via OpenD, subscribe kline, pull history, combine to DataFrame
        return pd.DataFrame(columns=["datetime","open","high","low","close","volume"])
