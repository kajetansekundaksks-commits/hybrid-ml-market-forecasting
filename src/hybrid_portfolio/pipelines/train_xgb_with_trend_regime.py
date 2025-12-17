"""
Train XGBoost models using dataset enriched with trend_regime feature.

Input:
- data/processed/thesis_features_with_trend_regime.parquet

Output:
- logs/results_xgb_trend_regime_<timestamp>.json

Models:
- XGBRegressor: predicts target_return_7d
- XGBClassifier: predicts target_direction_7d
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    accuracy_score,
    roc_auc_score,
)
from xgboost import XGBRegressor, XGBClassifier


DATA_PATH = Path("data/processed/thesis_features_with_trend_regime.parquet")
LOGS_DIR = Path("logs")
LOGS_DIR.mkdir(parents=True, exist_ok=True)


TARGET_REG = "target_return_7d"
TARGET_CLS = "target_direction_7d"


def time_split(df: pd.DataFrame, train_frac: float = 0.8):
    split_idx = int(len(df) * train_frac)
    train = df.iloc[:split_idx].copy()
    test = df.iloc[split_idx:].copy()
    return train, test


def run_training():
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = LOGS_DIR / f"results_xgb_trend_regime_{ts}.json"

    print("[XGB+TREND] Loading dataset:", DATA_PATH)
    df = pd.read_parquet(DATA_PATH)

    # very important: remove NaNs before ML
    df = df.dropna()

    # sanity check
    for col in [TARGET_REG, TARGET_CLS, "trend_regime"]:
        if col not in df.columns:
            raise KeyError(f"Missing column in dataset: {col}")

    # split
    train_df, test_df = time_split(df, train_frac=0.8)
    print(f"[XGB+TREND] Train size: {len(train_df)}, Test size: {len(test_df)}")

    X_train = train_df.drop(columns=[TARGET_REG, TARGET_CLS])
    y_reg_train = train_df[TARGET_REG].astype(float)
    y_cls_train = train_df[TARGET_CLS].astype(int)

    X_test = test_df.drop(columns=[TARGET_REG, TARGET_CLS])
    y_reg_test = test_df[TARGET_REG].astype(float)
    y_cls_test = test_df[TARGET_CLS].astype(int)

    print("[XGB+TREND] Feature count:", X_train.shape[1])

    # ---- Regression ----
    print("[XGB+TREND] Training XGBoost Regression...")
    reg = XGBRegressor(
        n_estimators=400,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        reg_alpha=0.0,
        random_state=42,
        n_jobs=-1,
        tree_method="hist",
        objective="reg:squarederror",
    )
    reg.fit(X_train, y_reg_train)

    pred_reg = reg.predict(X_test)
    rmse = float(np.sqrt(mean_squared_error(y_reg_test, pred_reg)))
    mae = float(mean_absolute_error(y_reg_test, pred_reg))

    # ---- Classification ----
    print("[XGB+TREND] Training XGBoost Classification...")
    cls = XGBClassifier(
        n_estimators=400,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        reg_alpha=0.0,
        random_state=42,
        n_jobs=-1,
        tree_method="hist",
        eval_metric="logloss",
        objective="binary:logistic",
    )
    cls.fit(X_train, y_cls_train)

    pred_cls = cls.predict(X_test)
    proba_cls = cls.predict_proba(X_test)[:, 1]

    acc = float(accuracy_score(y_cls_test, pred_cls))
    auc = float(roc_auc_score(y_cls_test, proba_cls))

    results = {
        "timestamp": datetime.now().isoformat(),
        "dataset": str(DATA_PATH),
        "feature_count": int(X_train.shape[1]),
        "includes_trend_regime": True,
        "xgb_regression": {"rmse": rmse, "mae": mae},
        "xgb_classification": {"accuracy": acc, "roc_auc": auc},
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)

    print("[XGB+TREND] Done.")
    print("[XGB+TREND] Results saved to:", out_path)
    print(results)


if __name__ == "__main__":
    run_training()
