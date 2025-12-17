"""
Offline training pipeline that loads data, generates features, trains models,
and stores all artifacts for later backtesting.
"""
"""
Offline training pipeline - STEP 1 (MVP).

For now:
- loads configuration,
- downloads historical price data,
- saves raw data to disk,
- prints basic info to the console.

Later this file will be extended with feature generation and model training.
"""

from pathlib import Path

from hybrid_portfolio.utils.config_loader import load_config
from hybrid_portfolio.data_ingestion.market_data_loader import download_price_history
from hybrid_portfolio.data_ingestion.data_saver import save_dataframe
from hybrid_portfolio.features.market_features import add_market_features
from hybrid_portfolio.features.technical_features import (
    add_sma, add_ema, add_rsi, add_macd, add_bollinger_bands, add_atr, add_candlestick_patterns
)
from hybrid_portfolio.features.target_generation import add_target_returns

def run_training(config_path: str | Path) -> None:
    cfg = load_config(config_path)

    tickers = cfg["assets"]["tickers"]
    start = cfg["data"]["start"]
    end = cfg["data"]["end"]
    interval = cfg["data"].get("interval", "1d")
    raw_path = cfg["paths"]["raw_data"]

    print(f"[TRAIN] Loading market data for tickers: {tickers}")
    df = download_price_history(tickers=tickers, start=start, end=end, interval=interval)

    print("[TRAIN] Sample of downloaded data:")
    print(df.head())

    print(f"[TRAIN] Saving raw data to: {raw_path}")
    save_dataframe(df, raw_path)

    print("[TRAIN] Raw data saved. Starting feature engineering...")

    # ------------------------------
    # FEATURE ENGINEERING
    # ------------------------------


    print("[TRAIN] Generating market features...")
    df_feat = add_market_features(df)

    print("[TRAIN] Adding technical indicators (SMA, EMA, RSI, MACD, Bollinger, ATR)...")
    df_feat = add_sma(df_feat)
    df_feat = add_ema(df_feat)
    df_feat = add_rsi(df_feat)
    df_feat = add_macd(df_feat)
    df_feat = add_bollinger_bands(df_feat)
    df_feat = add_atr(df_feat)

    print("[TRAIN] Adding candlestick pattern features...")
    df_feat = add_candlestick_patterns(df_feat)

    print("[TRAIN] Adding GARCH volatility...")
    from hybrid_portfolio.models.garch_model import add_garch_features
    df_feat = add_garch_features(df_feat)

    print("[TRAIN] Generating target variables...")
    df_feat = add_target_returns(df_feat, horizon=7)
    
    
    processed_path = cfg["paths"]["processed"]
    print(f"[TRAIN] Saving processed dataset to: {processed_path}")
    save_dataframe(df_feat, processed_path)

    print("[TRAIN] Feature engineering complete. Processed dataset saved.")


if __name__ == "__main__":
    config = Path("configs/thesis_experiment.yaml")
    run_training(config)