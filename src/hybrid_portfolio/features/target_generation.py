"""
Target generation for predictive modeling.

Creates:
- future 7-day log return per asset
- binary direction label (1 = up, 0 = down)
"""

import pandas as pd
import numpy as np


def add_target_returns(df: pd.DataFrame, horizon: int = 7) -> pd.DataFrame:
    """
    Adds future log-return and direction classification target.

    Parameters
    ----------
    df : pd.DataFrame
        MultiIndex DataFrame indexed by (date, ticker)
        containing at least a 'close' column.
    horizon : int
        Number of days into the future for the target.

    Returns
    -------
    pd.DataFrame
        DataFrame with added columns:
        - target_return_{horizon}d
        - target_direction_{horizon}d
    """

    df = df.copy()

    # future close price per ticker
    future_close = (
        df.groupby(level="ticker")["close"]
          .shift(-horizon)
    )

    # log-return target
    df[f"target_return_{horizon}d"] = np.log(future_close / df["close"])

    # directional (classification) target
    df[f"target_direction_{horizon}d"] = (
        df[f"target_return_{horizon}d"] > 0
    ).astype(int)

    return df
