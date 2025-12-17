"""
Train final XGBoost models using tuned hyperparameters.
Models saved to: models/final/
"""

import json
import glob
import os
from pathlib import Path
import pandas as pd
import numpy as np
from xgboost import XGBRegressor, XGBClassifier
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error,
    accuracy_score, roc_auc_score
)
from datetime import datetime


# ================================================
# AUTOMATICALLY LOAD LATEST TUNING FILE
# ================================================
def load_latest_tuning_file():
    tuning_files = glob.glob("logs/tuning_results_*.json")

    if not tuning_files:
        raise FileNotFoundError(
            "❌ No tuning_results_*.json found in logs/. "
            "Run tune_models.py first!"
        )

    latest_file = max(tuning_files, key=os.path.getmtime)
    print(f"[FINAL] Using tuning file: {latest_file}")

    with open(latest_file, "r") as f:
        tuning_data = json.load(f)

    return tuning_data


# ================================================
# PATHS
# ================================================
DATA_PATH = Path("data/processed/thesis_features_reduced.parquet")
MODEL_DIR = Path("models/final")
MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_PATH = Path("logs/final_model_report.json")


# ================================================
# MAIN TRAINING PIPELINE
# ================================================
def train_final_models():

    # Load tuned params
    tuning_data = load_latest_tuning_file()
    reg_params = tuning_data["xgboost_regression"]["best_params"]
    cls_params = tuning_data["xgboost_classification"]["best_params"]

    # ------------------------------------------------------------
    # Load dataset
    # ------------------------------------------------------------
    print("[FINAL] Loading reduced dataset...")
    df = pd.read_parquet(DATA_PATH).dropna()

    print("[FINAL] Preparing data...")
    X = df.drop(columns=["target_return_7d", "target_direction_7d"])
    y_reg = df["target_return_7d"]
    y_cls = df["target_direction_7d"]

    # time-based split (80% train / 20% test)
    split_idx = int(len(df) * 0.8)

    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_reg_train, y_reg_test = y_reg.iloc[:split_idx], y_reg.iloc[split_idx:]
    y_cls_train, y_cls_test = y_cls.iloc[:split_idx], y_cls.iloc[split_idx:]

    # ------------------------------------------------------------
    # Train FINAL Regression Model
    # ------------------------------------------------------------
    print("[FINAL] Training XGBoost Regression...")

    reg_model = XGBRegressor(
        **reg_params,
        objective="reg:squarederror",
        n_jobs=-1,
        tree_method="hist"
    )

    reg_model.fit(X_train, y_reg_train)
    preds_reg = reg_model.predict(X_test)

    reg_rmse = float(np.sqrt(mean_squared_error(y_reg_test, preds_reg)))
    reg_mae = float(mean_absolute_error(y_reg_test, preds_reg))

    reg_model.save_model(str(MODEL_DIR / "xgb_reg_final.json"))

    # ------------------------------------------------------------
    # Train FINAL Classification Model
    # ------------------------------------------------------------
    print("[FINAL] Training XGBoost Classification...")

    cls_model = XGBClassifier(
        **cls_params,
        objective="binary:logistic",
        n_jobs=-1,
        eval_metric="logloss",
        tree_method="hist"
    )

    cls_model.fit(X_train, y_cls_train)

    preds_cls = cls_model.predict(X_test)
    probs_cls = cls_model.predict_proba(X_test)[:, 1]

    cls_acc = float(accuracy_score(y_cls_test, preds_cls))
    cls_auc = float(roc_auc_score(y_cls_test, probs_cls))

    cls_model.save_model(str(MODEL_DIR / "xgb_cls_final.json"))

    # ------------------------------------------------------------
    # Save Summary Report
    # ------------------------------------------------------------
    report = {
        "timestamp": datetime.now().isoformat(),
        "feature_count": X.shape[1],
        "regression": {
            "rmse": reg_rmse,
            "mae": reg_mae,
            "best_params": reg_params
        },
        "classification": {
            "accuracy": cls_acc,
            "roc_auc": cls_auc,
            "best_params": cls_params
        }
    }

    with open(REPORT_PATH, "w") as f:
        json.dump(report, f, indent=4)

    print("\n[FINAL] Training complete!")
    print("[FINAL] Report saved to:", REPORT_PATH)
    print("[FINAL] Models saved to:", MODEL_DIR)


if __name__ == "__main__":
    train_final_models()
