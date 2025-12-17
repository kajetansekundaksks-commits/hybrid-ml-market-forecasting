"""
Reduce dataset to top selected market features + news sentiment features.
"""

from pathlib import Path
import pandas as pd


# ======================================
# TOP MARKET FEATURES (unchanged)
# ======================================

TOP_FEATURES = [
    # Momentum
    "return_mean_5", "return_mean_10", "return_mean_20", "return_mean_60",

    # Trend
    "macd_slow", "macd", "macd_signal",
    "ema_10", "ema_20",
    "sma_20", "sma_50",

    # Volatility / risk
    "volatility_10", "volatility_60",
    "atr", "garch_vol",

    # Breakout structure
    "close_max_5", "close_max_20", "close_max_60",
    "close_min_5", "close_min_20", "close_min_60",

    # Bollinger Bands
    "bb_upper", "bb_lower", "bb_mid",

    # Simple return
    "return_simple",
]

# ======================================
# NEWS SENTIMENT FEATURES
# ======================================

NEWS_FEATURES = [
    "news_sentiment_mean",
    "news_sentiment_std",
    "news_sentiment_count",
]

TARGETS = ["target_return_7d", "target_direction_7d"]


# ======================================
# PIPELINE
# ======================================

def run_feature_reduction():

    input_path = Path("data/processed/thesis_features_with_news_sentiment.parquet")
    output_path = Path("data/processed/thesis_features_reduced_with_news.parquet")

    print("[REDUCE+NEWS] Loading dataset...")
    df = pd.read_parquet(input_path)

    wanted = TOP_FEATURES + NEWS_FEATURES + TARGETS
    available = [c for c in wanted if c in df.columns]
    missing = [c for c in wanted if c not in df.columns]

    if missing:
        print("[REDUCE+NEWS] WARNING missing columns:", missing)

    df_reduced = df[available].copy()

    print("[REDUCE+NEWS] Saving reduced dataset to:", output_path)
    df_reduced.to_parquet(output_path)

    print("[REDUCE+NEWS] Done.")
    print("[REDUCE+NEWS] Feature count:",
          len([c for c in available if c not in TARGETS]))


if __name__ == "__main__":
    run_feature_reduction()
