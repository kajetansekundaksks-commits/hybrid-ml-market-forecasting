"""
Train baseline ML models (Linear + Logistic Regression)
using reduced features WITH news sentiment.
"""

import json
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from hybrid_portfolio.models.baseline.linear_regression import LinearRegressionModel
from hybrid_portfolio.models.baseline.logistic_regression import LogisticRegressionModel


DATA_PATH = Path("data/processed/thesis_features_reduced_with_news.parquet")
LOGS_DIR = Path("logs")
LOGS_DIR.mkdir(exist_ok=True, parents=True)


def run_training():

    print("[ML+NEWS] Loading dataset...")
    df = pd.read_parquet(DATA_PATH).dropna()

    X = df.drop(columns=["target_return_7d", "target_direction_7d"])
    y_reg = df["target_return_7d"]
    y_cls = df["target_direction_7d"]

    # time-aware split
    split_idx = int(len(df) * 0.8)

    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_reg_train, y_reg_test = y_reg.iloc[:split_idx], y_reg.iloc[split_idx:]
    y_cls_train, y_cls_test = y_cls.iloc[:split_idx], y_cls.iloc[split_idx:]

    results = {}

    # -----------------------
    # Linear Regression
    # -----------------------
    print("[ML+NEWS] Training Linear Regression...")
    lr = LinearRegressionModel()
    lr.fit(X_train, y_reg_train)
    results["linear_regression"] = lr.evaluate(X_test, y_reg_test)

    # -----------------------
    # Logistic Regression
    # -----------------------
    print("[ML+NEWS] Training Logistic Regression...")
    logreg = LogisticRegressionModel()
    logreg.fit(X_train, y_cls_train)
    results["logistic_regression"] = logreg.evaluate(X_test, y_cls_test)

    output = {
        "timestamp": datetime.now().isoformat(),
        "feature_count": X.shape[1],
        "results": results,
    }

    out_path = LOGS_DIR / f"results_baseline_with_news_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=4)

    print("[ML+NEWS] Results saved to:", out_path)


if __name__ == "__main__":
    run_training()
