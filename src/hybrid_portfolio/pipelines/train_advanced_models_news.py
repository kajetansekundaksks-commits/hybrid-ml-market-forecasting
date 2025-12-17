"""
Train advanced ML models (XGBoost) with news sentiment features.
Comparison vs no-news version.
"""

from pathlib import Path
import json
from datetime import datetime

import pandas as pd
import numpy as np

from xgboost import XGBRegressor, XGBClassifier
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.metrics import accuracy_score, roc_auc_score


# ==============================
# Paths
# ==============================
DATA_PATH = Path("data/processed/thesis_features_reduced_with_news.parquet")
LOGS_DIR = Path("logs")
LOGS_DIR.mkdir(parents=True, exist_ok=True)

RESULTS_PATH = LOGS_DIR / "results_advanced_news.json"


# ==============================
# Best params (from Optuna)
# ==============================
XGB_REG_PARAMS = {
    "n_estimators": 203,
    "learning_rate": 0.011974875306656406,
    "max_depth": 10,
    "subsample": 0.5054755948498416,
    "colsample_bytree": 0.9854350020320751,
    "reg_lambda": 3.178805436189224,
    "reg_alpha": 4.996490251300107,
    "objective": "reg:squarederror",
    "n_jobs": -1,
    "tree_method": "hist",
}

XGB_CLS_PARAMS = {
    "n_estimators": 503,
    "learning_rate": 0.16338111276153067,
    "max_depth": 10,
    "subsample": 0.6486919928150612,
    "colsample_bytree": 0.8228688507306394,
    "reg_lambda": 2.222011277745782,
    "reg_alpha": 4.56702439463693,
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "n_jobs": -1,
    "tree_method": "hist",
}


def run_training():
    print("[ADV+NEWS] Loading dataset...")
    df = pd.read_parquet(DATA_PATH).dropna()
    print("[ADV+NEWS] Dataset loaded.")

    X = df.drop(columns=["target_return_7d", "target_direction_7d"])
    y_reg = df["target_return_7d"]
    y_cls = df["target_direction_7d"]

    split_idx = int(len(df) * 0.8)

    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_reg_train, y_reg_test = y_reg.iloc[:split_idx], y_reg.iloc[split_idx:]
    y_cls_train, y_cls_test = y_cls.iloc[:split_idx], y_cls.iloc[split_idx:]

    # ==========================
    # Regression
    # ==========================
    print("[ADV+NEWS] Training XGBoost Regression...")
    reg = XGBRegressor(**XGB_REG_PARAMS)
    reg.fit(X_train, y_reg_train)

    pred_reg = reg.predict(X_test)
    rmse = float(np.sqrt(mean_squared_error(y_reg_test, pred_reg)))
    mae = float(mean_absolute_error(y_reg_test, pred_reg))

    # ==========================
    # Classification
    # ==========================
    print("[ADV+NEWS] Training XGBoost Classification...")
    cls = XGBClassifier(**XGB_CLS_PARAMS)
    cls.fit(X_train, y_cls_train)

    pred_cls = cls.predict(X_test)
    prob_cls = cls.predict_proba(X_test)[:, 1]

    acc = float(accuracy_score(y_cls_test, pred_cls))
    auc = float(roc_auc_score(y_cls_test, prob_cls))

    results = {
        "timestamp": datetime.now().isoformat(),
        "feature_count": X.shape[1],
        "news_features": [
            "news_sentiment_mean",
            "news_sentiment_std",
            "news_sentiment_count",
        ],
        "xgb_regression": {
            "rmse": rmse,
            "mae": mae,
        },
        "xgb_classification": {
            "accuracy": acc,
            "roc_auc": auc,
        },
    }

    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=4)

    print("[ADV+NEWS] Results saved to:", RESULTS_PATH)
    print(results)


if __name__ == "__main__":
    run_training()
