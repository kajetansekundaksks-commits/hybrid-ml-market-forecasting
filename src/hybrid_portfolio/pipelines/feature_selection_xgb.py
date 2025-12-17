"""
Analyze feature importance for XGBoost classification model.

Outputs:
- tree-based importance (from feature_importances_)
- permutation importance (ROC-AUC based)

Results are saved to:
- logs/feature_importance_xgb_tree.csv
- logs/feature_importance_xgb_perm.csv
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd

from hybrid_portfolio.pipelines.build_dataset import build_dataset
from hybrid_portfolio.models.advanced.xgboost_model import XGBoostDirectionModel
from hybrid_portfolio.features.feature_selection import (
    tree_feature_importance,
    permutation_feature_importance,
)


def run_feature_selection_xgb():
    print("[FEAT SEL] Loading dataset...")
    ds = build_dataset("data/processed/thesis_features.parquet")

    X_train = ds["X_train"]
    X_test = ds["X_test"]
    y_class_train = ds["y_class_train"]
    y_class_test = ds["y_class_test"]
    feature_names = ds["feature_columns"]

    print(f"[FEAT SEL] Dataset loaded. Features: {len(feature_names)}")

    # -------------------------------------------------
    # Train XGBoost classifier on training set
    # -------------------------------------------------
    print("[FEAT SEL] Training XGBoostDirectionModel...")
    model = XGBoostDirectionModel()
    model.fit(X_train, y_class_train)

    # -------------------------------------------------
    # Tree-based feature importance
    # -------------------------------------------------
    print("[FEAT SEL] Computing tree-based feature importance...")
    # model.model is the underlying XGBClassifier
    tree_imp_df = tree_feature_importance(
        feature_importances=model.model.feature_importances_,
        feature_names=feature_names,
    )

    # -------------------------------------------------
    # Permutation importance (on test set)
    # -------------------------------------------------
    print("[FEAT SEL] Computing permutation importance (ROC-AUC)...")
    perm_imp_df = permutation_feature_importance(
        model=model.model,
        X=X_test,
        y=y_class_test,
        feature_names=feature_names,
        scoring="roc_auc",
        n_repeats=10,
        random_state=42,
    )

    # -------------------------------------------------
    # Save results
    # -------------------------------------------------
    logs_dir = Path("logs")
    logs_dir.mkdir(exist_ok=True, parents=True)

    tree_path = logs_dir / "feature_importance_xgb_tree.csv"
    perm_path = logs_dir / "feature_importance_xgb_perm.csv"

    tree_imp_df.to_csv(tree_path, index=False)
    perm_imp_df.to_csv(perm_path, index=False)

    # Also save top-20 summary to JSON
    summary_path = logs_dir / "feature_importance_xgb_summary.json"
    summary = {
        "top20_tree": tree_imp_df.head(20).to_dict(orient="records"),
        "top20_perm": perm_imp_df.head(20).to_dict(orient="records"),
    }
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=4)

    print(f"[FEAT SEL] Tree importance saved to: {tree_path}")
    print(f"[FEAT SEL] Permutation importance saved to: {perm_path}")
    print(f"[FEAT SEL] Summary saved to: {summary_path}")

    print("\n[FEAT SEL] Top 10 features (tree-based):")
    print(tree_imp_df.head(10))

    print("\n[FEAT SEL] Top 10 features (permutation importance):")
    print(perm_imp_df.head(10))


if __name__ == "__main__":
    run_feature_selection_xgb()
