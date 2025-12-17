"""
Reduce dataset to top selected features for ML training.
"""

import pandas as pd
from pathlib import Path

TOP_FEATURES = [
    "return_mean_5", "return_mean_10", "return_mean_20", "return_mean_60",
    "macd_slow", "macd", "macd_signal",
    "ema_10", "ema_20",
    "sma_20", "sma_50",
    "volatility_10", "volatility_60",
    "atr", "garch_vol",
    "close_max_5", "close_max_20", "close_max_60",
    "close_min_5", "close_min_20", "close_min_60",
    "bb_upper", "bb_lower", "bb_mid",
    "return_simple"
]

def run_feature_reduction():
    input_path = Path("data/processed/thesis_features.parquet")
    output_path = Path("data/processed/thesis_features_reduced.parquet")

    print("[REDUCE] Loading dataset...")
    df = pd.read_parquet(input_path)

    print("[REDUCE] Selecting top features...")

    # Features present in dataset
    available = [f for f in TOP_FEATURES if f in df.columns]

    # Detect target columns automatically
    possible_targets = [
        "future_return", "future_direction",
        "target_return_7d", "target_direction_7d",
        "y_reg", "y_class"
    ]
    detected_targets = [t for t in possible_targets if t in df.columns]

    if not detected_targets:
        print("[REDUCE] ERROR: No target columns found in dataset!")
        print("Available columns:", df.columns.tolist())
        return

    print("[REDUCE] Found target columns:", detected_targets)

    df_reduced = df[available + detected_targets]

    print("[REDUCE] Saving reduced dataset to:", output_path)
    df_reduced.to_parquet(output_path)

    print("[REDUCE] Done. Selected feature count:", len(available))

if __name__ == "__main__":
    run_feature_reduction()
