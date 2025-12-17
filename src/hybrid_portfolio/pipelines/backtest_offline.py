"""
Pipeline for running offline backtests using stored model predictions
and benchmark strategies.
"""
import json
from pathlib import Path
import pandas as pd

from hybrid_portfolio.pipelines.build_dataset import build_dataset
from hybrid_portfolio.models.advanced.xgboost_model import XGBoostModels
from hybrid_portfolio.backtesting.backtest_engine import run_backtest

def run_backtest_pipeline():
    print("[BACKTEST] Loading dataset...")
    data = build_dataset("data/processed/thesis_features.parquet")

    X_test = data["X_test"]
    y_test_reg = data["y_reg_test"]
    y_test_class = data["y_class_test"]

    print("[BACKTEST] Training XGBoost classifier...")
    xgb = XGBoostModels()
    xgb.fit(
        X_train=data["X_train"], 
        y_reg_train=data["y_reg_train"], 
        y_class_train=data["y_class_train"]
    )

    print("[BACKTEST] Predicting probabilities on test set...")
    pred_proba = xgb.classifier.predict_proba(X_test)[:, 1]

    # Future returns = actual next-day returns (our regression target)
    future_returns = y_test_reg

    print("[BACKTEST] Running backtest...")
    result = run_backtest(
        pred_proba=pd.Series(pred_proba, index=X_test.index),
        future_returns=future_returns
    )

    # Save metrics only
    output_path = Path("logs/backtest_results.json")
    with open(output_path, "w") as f:
        json.dump(result["metrics"], f, indent=4)

    print("[BACKTEST] Backtest metrics:")
    print(result["metrics"])
    print(f"[BACKTEST] Results saved to: {output_path}")


if __name__ == "__main__":
    run_backtest_pipeline()
