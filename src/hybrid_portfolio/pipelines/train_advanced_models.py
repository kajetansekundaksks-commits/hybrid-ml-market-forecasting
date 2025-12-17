"""
Train advanced ML models (RandomForest + XGBoost)
using reduced feature dataset.
"""

import json
from datetime import datetime
from pathlib import Path
import pandas as pd

from hybrid_portfolio.models.advanced.random_forest import (
    RandomForestReturnModel,
    RandomForestDirectionModel,
)

from hybrid_portfolio.models.advanced.xgboost_model import (
    XGBoostReturnModel,
    XGBoostDirectionModel,
)


def run_training():
    input_path = Path("data/processed/thesis_features_reduced.parquet")
    output_path = Path(f"logs/results_advanced_reduced_{datetime.now():%Y%m%d_%H%M%S}.json")

    print("[ADV ML] Loading dataset...")
    df = pd.read_parquet(input_path)
    df = df.dropna()
    print("[ADV ML] Dataset loaded.")

    X = df.drop(columns=["future_return", "future_direction"])
    y_reg = df["future_return"]
    y_cls = df["future_direction"]

    split = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_reg_train, y_reg_test = y_reg.iloc[:split], y_reg.iloc[split:]
    y_cls_train, y_cls_test = y_cls.iloc[:split], y_cls.iloc[split:]

    results = {}

    # =======================
    # RANDOM FOREST
    # =======================
    print("[ADV ML] Training RandomForest models...")

    rf_reg = RandomForestReturnModel()
    rf_reg.fit(X_train, y_reg_train)
    results["rf_regression"] = rf_reg.evaluate(X_test, y_reg_test)

    rf_cls = RandomForestDirectionModel()
    rf_cls.fit(X_train, y_cls_train)
    results["rf_classification"] = rf_cls.evaluate(X_test, y_cls_test)

    # =======================
    # XGBOOST
    # =======================
    print("[ADV ML] Training XGBoost models...")

    xgb_reg = XGBoostReturnModel()
    xgb_reg.fit(X_train, y_reg_train)
    results["xgb_regression"] = xgb_reg.evaluate(X_test, y_reg_test)

    xgb_cls = XGBoostDirectionModel()
    xgb_cls.fit(X_train, y_cls_train)
    results["xgb_classification"] = xgb_cls.evaluate(X_test, y_cls_test)

    # =======================
    # SAVE RESULTS
    # =======================
    print("[ADV ML] Results saved to:", output_path)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=4)

    print("[ADV ML] Training complete.")


if __name__ == "__main__":
    run_training()
