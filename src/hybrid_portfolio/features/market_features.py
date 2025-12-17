"""
Market-derived features built directly from OHLCV price data.

These features are classical econometric & quantitative descriptors:
- simple returns
- log returns
- rolling volatility
- rolling mean
- rolling min/max
"""

import numpy as np
import pandas as pd


def add_market_features(
    df: pd.DataFrame,
    windows: list[int] = [5, 10, 20, 60]
) -> pd.DataFrame:
    """
    Adds standard market features to a multi-asset OHLCV dataframe.

    Parameters
    ----------
    df : pd.DataFrame
        MultiIndex dataframe indexed by (date, ticker)
        containing columns: open, high, low, close, adj_close, volume.
    windows : list[int]
        Rolling windows for volatility, mean, min, max.

    Returns
    -------
    pd.DataFrame
        DataFrame with added market features.
    """

    df = df.copy()

    # ------- BASIC RETURNS -------
    df["return_simple"] = df.groupby(level="ticker")["close"].pct_change()

    # safe log returns (no apply!)
    df["return_log"] = (
        np.log(df["close"]) -
        np.log(df.groupby(level="ticker")["close"].shift(1))
    )

    # ------- ROLLING FEATURES -------
    for w in windows:

        # volatility (std of log returns)
        df[f"volatility_{w}"] = (
            df.groupby(level="ticker")["return_log"]
            .rolling(w)
            .std()
            .reset_index(level=0, drop=True)
        )

        # rolling mean of log returns
        df[f"return_mean_{w}"] = (
            df.groupby(level="ticker")["return_log"]
            .rolling(w)
            .mean()
            .reset_index(level=0, drop=True)
        )

        # rolling price max/min
        df[f"close_max_{w}"] = (
            df.groupby(level="ticker")["close"]
            .rolling(w)
            .max()
            .reset_index(level=0, drop=True)
        )

        df[f"close_min_{w}"] = (
            df.groupby(level="ticker")["close"]
            .rolling(w)
            .min()
            .reset_index(level=0, drop=True)
        )

    return df
