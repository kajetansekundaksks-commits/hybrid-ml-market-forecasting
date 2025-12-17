"""
GARCH model wrapper:
- fits GARCH(1,1) to each asset's return series
- extracts conditional volatility as feature
"""

import pandas as pd
import numpy as np
from arch import arch_model


def fit_garch_11(returns: pd.Series):
    """
    Fit GARCH(1,1) to a single asset return series.
    Returns conditional volatility (sigma_t).
    """

    # arch cannot handle NaNs
    clean_returns = returns.dropna()

    if len(clean_returns) < 100:
        # not enough data to fit model
        return pd.Series(np.nan, index=returns.index)

    try:
        model = arch_model(clean_returns, vol="Garch", p=1, q=1, rescale=False)
        res = model.fit(disp="off")

        # sigma_t aligned to original index
        sigma = res.conditional_volatility
        sigma = sigma.reindex(returns.index)
        return sigma

    except Exception:
        # if model fails, return NaNs
        return pd.Series(np.nan, index=returns.index)


def add_garch_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add GARCH(1,1) conditional volatility per asset.
    Input df must have MultiIndex with levels: [date, ticker]
    """

    df = df.copy()

    garch_vol_list = []

    for ticker in df.index.get_level_values("ticker").unique():
        asset_df = df.xs(ticker, level="ticker")

        # compute log return (if not already present)
        if "return_log" in asset_df.columns:
            ret = asset_df["return_log"]
        else:
            ret = np.log(asset_df["close"]).diff()

        sigma = fit_garch_11(ret)
        sigma.name = (ticker, "garch_vol")

        garch_vol_list.append(sigma)

    # Combine
    garch_df = pd.concat(garch_vol_list)
    garch_df.index = df.index  # align index

    df["garch_vol"] = garch_df

    return df
