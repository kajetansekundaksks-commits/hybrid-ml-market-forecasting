"""
Train baseline ML models on reduced feature dataset.
"""

import json
from datetime import datetime
from pathlib import Path
import pandas as pd

from hybrid_portfolio.models.baseline.linear_regression import LinearRegressionModel
from hybrid_portfolio.models.baseline.logistic_regression import LogisticRegressionModel


def run_training():
    input_path = Path("data/processed/thesis_features_reduced.parquet")
    output_path = Path(f"logs/results_baseline_reduced_{datetime.now():%Y%m%d_%H%M%S}.json")

    print("[ML TRAIN] Loading dataset...")
    df = pd.read_parquet(input_path)
    df = df.dropna() 
    print("[ML TRAIN] Dataset loaded.")

    # Correct target names
    X = df.drop(columns=["target_return_7d", "target_direction_7d"])
    y_reg = df["target_return_7d"]
    y_cls = df["target_direction_7d"]

    # Train/test split
    split = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_reg_train, y_reg_test = y_reg.iloc[:split], y_reg.iloc[split:]
    y_cls_train, y_cls_test = y_cls.iloc[:split], y_cls.iloc[split:]

    results = {}

    # =======================
    # Linear Regression
    # =======================
    print("[ML TRAIN] Training Linear Regression model...")
    lr = LinearRegressionModel()
    lr.fit(X_train, y_reg_train)
    results["linear_regression"] = lr.evaluate(X_test, y_reg_test)
    print("[ML TRAIN] Linear Regression Results:", results["linear_regression"])

    # =======================
    # Logistic Regression
    # =======================
    print("[ML TRAIN] Training Logistic Regression model...")
    logreg = LogisticRegressionModel()
    logreg.fit(X_train, y_cls_train)
    results["logistic_regression"] = logreg.evaluate(X_test, y_cls_test)
    print("[ML TRAIN] Logistic Regression Results:", results["logistic_regression"])

    # =======================
    # SAVE RESULTS
    # =======================
    print("[ML TRAIN] Saving results to:", output_path)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=4)

    print("[ML TRAIN] Training complete.")


if __name__ == "__main__":
    run_training()
