"""
Module responsible for downloading and preprocessing market OHLCV data.
Provides unified access to price history for any list of tickers.
"""
from typing import List

import pandas as pd
import yfinance as yf


def download_price_history(
    tickers: List[str],
    start: str,
    end: str,
    interval: str = "1d",
) -> pd.DataFrame:
    """
    Downloads OHLCV data ticker-by-ticker from Yahoo Finance.
    Handles:
    - MultiIndex columns returned for indices and futures
    - Series returned for some symbols
    - missing OHLC (reconstructed from Close)
    """

    df_all = []

    for t in tickers:
        print(f"[MARKET] Downloading: {t}")

        data = yf.download(
            tickers=t,
            start=start,
            end=end,
            interval=interval,
            auto_adjust=False,
            progress=False,
        )

        if data is None or data.empty:
            print(f"[WARNING] No data returned for {t}. Skipping.")
            continue

        # ---- FIX 1: MultiIndex columns (indices, futures) ---- #
        if isinstance(data.columns, pd.MultiIndex):
            # Extract the first level only ("Open", "Close", etc.)
            data.columns = [col[0] for col in data.columns]

        # ---- FIX 2: If returned as Series → convert to DataFrame ---- #
        if isinstance(data, pd.Series):
            data = data.to_frame(name="close")

        # standardize column names
        data.columns = [c.lower().replace(" ", "_") for c in data.columns]

        # ---- FIX 3: ensure required OHLC columns exist ---- #
        if "close" not in data.columns:
            raise ValueError(f"Ticker {t} has no 'close' price. Unexpected format.")

        for col in ["open", "high", "low"]:
            if col not in data.columns:
                data[col] = data["close"]

        if "adj_close" not in data.columns:
            data["adj_close"] = data["close"]

        if "volume" not in data.columns:
            data["volume"] = 0  # many indices have no volume

        # rename index
        data.index.name = "date"

        # add ticker column
        data["ticker"] = t

        df_all.append(data.reset_index())

    if not df_all:
        raise ValueError("No data downloaded for any ticker.")

    df = pd.concat(df_all, ignore_index=True)

    # Final MultiIndex
    df = df.set_index(["date", "ticker"]).sort_index()

    return df
