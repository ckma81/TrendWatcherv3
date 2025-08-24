from __future__ import annotations
from abc import ABC, abstractmethod
import pandas as pd

class BaseProvider(ABC):
    """Interface for price providers returning a DataFrame with columns:
    ['datetime','open','high','low','close','volume'] indexed by datetime (tz-aware if possible).
    """
    name: str = "base"

    @abstractmethod
    def fetch(self, symbol: str, interval: str = "1m", lookback: str = "7d") -> pd.DataFrame:
        ...

SUPPORTED_INTERVALS = {
    "1m":"1m", "3m":"3m", "5m":"5m", "15m":"15m", "30m":"30m",
    "1h":"60m", "4h":"240m", "1d":"1d"
}
