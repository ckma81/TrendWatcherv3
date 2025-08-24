# inside strategies/breakout_v2.py
from indicators.features import add_indicators
from strategies.base import Strategy, as_series, ensure_ohlc

class BollingerBreakoutV2(Strategy):
    name = "Bollinger Breakout (filtered)"
    width_quantile = 0.60
    atr_mult_stop  = 1.5
    rsi_block_long = 75

    def generate(self, df):
        out = ensure_ohlc(df)
        # Self-heal: if required columns are missing, compute them
        needed = {"bb_mid","bb_low","bb_high","rsi14","atr14","sma50","sma200"}
        if any(n not in out.columns for n in needed):
            out = add_indicators(out)

        # now safe to access:
        mid  = as_series(out, "bb_mid")
        low  = as_series(out, "bb_low")
        high = as_series(out, "bb_high")
        # ... continue with your logic ...
        return out
