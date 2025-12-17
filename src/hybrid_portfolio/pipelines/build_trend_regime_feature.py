"""
Build trend regime feature based on SMA cross (SMA_20 vs SMA_50).

Regime definition:
- +1 : bullish regime (SMA_20 > SMA_50)
- -1 : bearish regime (SMA_20 < SMA_50)

Saved as:
data/processed/thesis_features_with_trend_regime.parquet
"""

from pathlib import Path
import pandas as pd
import numpy as np


INPUT_PATH = Path("data/processed/thesis_features_reduced_with_news.parquet")
OUTPUT_PATH = Path("data/processed/thesis_features_with_trend_regime.parquet")


def build_trend_regime():
    print("[TREND] Loading dataset...")
    df = pd.read_parquet(INPUT_PATH)

    if not {"sma_20", "sma_50"}.issubset(df.columns):
        raise ValueError("Missing SMA columns (sma_20, sma_50)")

    print("[TREND] Building trend regime feature...")
    df["trend_regime"] = np.where(
        df["sma_20"] > df["sma_50"], 1, -1
    )

    print("[TREND] Regime distribution:")
    print(df["trend_regime"].value_counts(normalize=True))

    print("[TREND] Saving dataset to:", OUTPUT_PATH)
    df.to_parquet(OUTPUT_PATH)

    print("[TREND] Done.")


if __name__ == "__main__":
    build_trend_regime()
