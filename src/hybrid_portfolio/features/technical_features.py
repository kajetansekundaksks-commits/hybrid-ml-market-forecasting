"""
Technical indicators for multi-asset OHLCV data.

Includes:
- SMA
- EMA
- RSI
- MACD
- Bollinger Bands
- ATR
- Basic candlestick patterns (hammer, engulfing, doji)
"""

import pandas as pd
import numpy as np


# ---------------------- MOVING AVERAGES ----------------------

def add_sma(df: pd.DataFrame, windows=[10, 20, 50]) -> pd.DataFrame:
    df = df.copy()
    for w in windows:
        df[f"sma_{w}"] = (
            df.groupby(level="ticker")["close"]
            .rolling(w)
            .mean()
            .reset_index(level=0, drop=True)
        )
    return df


def add_ema(df: pd.DataFrame, windows=[10, 20, 50]) -> pd.DataFrame:
    df = df.copy()
    for w in windows:
        df[f"ema_{w}"] = (
            df.groupby(level="ticker")["close"]
              .transform(lambda x: x.ewm(span=w, adjust=False).mean())
        )
    return df


# ---------------------- RSI ----------------------

def add_rsi(df: pd.DataFrame, window=14) -> pd.DataFrame:
    df = df.copy()

    def calc_rsi(close_series):
        delta = close_series.diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)

        avg_gain = gain.rolling(window).mean()
        avg_loss = loss.rolling(window).mean()

        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))
        return rsi

    df["rsi"] = (
        df.groupby(level="ticker")["close"]
          .transform(calc_rsi)
    )

    return df


# ---------------------- MACD ----------------------

def add_macd(df: pd.DataFrame,
             fast=12,
             slow=26,
             signal=9) -> pd.DataFrame:

    df = df.copy()

    # FAST EMA
    df["macd_fast"] = (
        df.groupby(level="ticker")["close"]
          .transform(lambda x: x.ewm(span=fast, adjust=False).mean())
    )

    # SLOW EMA
    df["macd_slow"] = (
        df.groupby(level="ticker")["close"]
          .transform(lambda x: x.ewm(span=slow, adjust=False).mean())
    )

    # MACD LINE
    df["macd"] = df["macd_fast"] - df["macd_slow"]

    # SIGNAL LINE (EMA of MACD)
    df["macd_signal"] = (
        df.groupby(level="ticker")["macd"]
          .transform(lambda x: x.ewm(span=signal, adjust=False).mean())
    )

    return df

# ---------------------- BOLLINGER BANDS ----------------------

def add_bollinger_bands(df: pd.DataFrame, window=20, k=2) -> pd.DataFrame:
    df = df.copy()

    m = (
        df.groupby(level="ticker")["close"]
        .rolling(window)
        .mean()
        .reset_index(level=0, drop=True)
    )
    s = (
        df.groupby(level="ticker")["close"]
        .rolling(window)
        .std()
        .reset_index(level=0, drop=True)
    )

    df["bb_mid"] = m
    df["bb_upper"] = m + k * s
    df["bb_lower"] = m - k * s

    return df


# ---------------------- ATR ----------------------

def add_atr(df: pd.DataFrame, window=14) -> pd.DataFrame:
    df = df.copy()

    high = df["high"]
    low = df["low"]
    prev_close = df.groupby(level="ticker")["close"].shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()

    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    df["atr"] = (
        tr.groupby(level="ticker")
        .rolling(window)
        .mean()
        .reset_index(level=0, drop=True)
    )

    return df


# ---------------------- CANDLESTICK PATTERNS ----------------------

def add_candlestick_patterns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    body = (df["close"] - df["open"]).abs()
    full_range = df["high"] - df["low"]
    upper_shadow = df["high"] - df[["open", "close"]].max(axis=1)
    lower_shadow = df[["open", "close"]].min(axis=1) - df["low"]

    # Hammer: long lower shadow, small body
    df["pattern_hammer"] = (
        (lower_shadow > 2 * body) & (upper_shadow < body)
    ).astype(int)

    # Engulfing: close > prev_close & open < prev_open
    df["pattern_bull_engulf"] = (
        (df.groupby(level="ticker")["close"].shift(1) < df["open"]) &
        (df.groupby(level="ticker")["open"].shift(1) > df["close"])
    ).astype(int)

    # Doji: body very small relative to range
    df["pattern_doji"] = (
        body < 0.1 * full_range
    ).astype(int)

    return df
