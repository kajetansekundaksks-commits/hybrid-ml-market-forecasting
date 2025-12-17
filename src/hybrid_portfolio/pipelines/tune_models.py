"""
Pipeline for hyperparameter tuning of advanced ML models (XGBoost)
using Optuna.
"""

import json
import pandas as pd
from pathlib import Path
from datetime import datetime

from hybrid_portfolio.models.tuning.tune_xgboost import (
    tune_xgb_regression,
    tune_xgb_classification,
)


def run_tuning_pipeline():

    print("[TUNE] Loading reduced dataset...")
    df = pd.read_parquet("data/processed/thesis_features_reduced.parquet")

    print("[TUNE] Preparing data...")

    # Drop all rows that contain NaN in any column
    df = df.dropna()

    print("[TUNE] After dropping NaN, dataset size:", df.shape)

    # targets added earlier
    y_reg = df["target_return_7d"]
    y_class = df["target_direction_7d"]

    X = df.drop(columns=["target_return_7d", "target_direction_7d"])

    print(f"[TUNE] Feature count: {X.shape[1]}")

    # ==================================================
    # TUNE XGBOOST REGRESSION
    # ==================================================
    print("\n[TUNE] Tuning XGBoost Regression...")
    best_params_reg, best_rmse = tune_xgb_regression(X, y_reg, n_trials=40)
    print("[TUNE] Best RMSE:", best_rmse)
    print("[TUNE] Best Params (Regression):")
    print(best_params_reg)

    # ==================================================
    # TUNE XGBOOST CLASSIFICATION
    # ==================================================
    print("\n[TUNE] Tuning XGBoost Classification...")
    best_params_cls, best_auc = tune_xgb_classification(X, y_class, n_trials=40)
    print("[TUNE] Best AUC:", best_auc)
    print("[TUNE] Best Params (Classification):")
    print(best_params_cls)

    # ==================================================
    # SAVE RESULTS
    # ==================================================
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = Path(f"logs/tuning_results_{timestamp}.json")

    results = {
        "xgboost_regression": {
            "best_rmse": float(best_rmse),
            "best_params": best_params_reg,
        },
        "xgboost_classification": {
            "best_auc": float(best_auc),
            "best_params": best_params_cls,
        }
    }

    print("\n[TUNE] Saving tuning results to:", output_path)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=4)

    print("[TUNE] DONE.")


if __name__ == "__main__":
    run_tuning_pipeline()
