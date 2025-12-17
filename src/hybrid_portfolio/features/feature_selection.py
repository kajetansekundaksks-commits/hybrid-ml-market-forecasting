"""
Tools for feature importance and feature selection.

We use:
- tree-based feature importance (from XGBoost / RandomForest)
- permutation importance (sklearn)
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance


def tree_feature_importance(
    feature_importances: np.ndarray,
    feature_names: Sequence[str],
) -> pd.DataFrame:
    """
    Build a sorted DataFrame of tree-based feature importances.

    Parameters
    ----------
    feature_importances : np.ndarray
        1D array of importances from model.feature_importances_.
    feature_names : Sequence[str]
        List of feature names in the same order as the model input.

    Returns
    -------
    DataFrame with columns ["feature", "importance"] sorted descending.
    """
    if feature_importances.ndim != 1:
        raise ValueError("feature_importances must be 1D array")

    if len(feature_importances) != len(feature_names):
        raise ValueError("Length of feature_importances and feature_names must match")

    df_imp = pd.DataFrame(
        {
            "feature": list(feature_names),
            "importance": feature_importances.astype(float),
        }
    )
    df_imp = df_imp.sort_values("importance", ascending=False).reset_index(drop=True)
    return df_imp


def permutation_feature_importance(
    model,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: Sequence[str],
    scoring: str = "roc_auc",
    n_repeats: int = 10,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Compute permutation importance for a fitted model.

    Parameters
    ----------
    model : fitted estimator with predict or predict_proba
    X : np.ndarray
        2D array of features (test or validation set).
    y : np.ndarray
        1D array of targets.
    feature_names : Sequence[str]
        List of feature names in the same order as X columns.
    scoring : str
        Sklearn-compatible scoring metric, e.g. "roc_auc", "neg_mean_squared_error".
    n_repeats : int
        Number of permutation repeats.
    random_state : int
        Random seed.

    Returns
    -------
    DataFrame with columns ["feature", "importance_mean", "importance_std"],
    sorted descending by importance_mean.
    """
    result = permutation_importance(
        model,
        X,
        y,
        scoring=scoring,
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=-1,
    )

    importances_mean = result.importances_mean
    importances_std = result.importances_std

    if len(importances_mean) != len(feature_names):
        raise ValueError("Length of importances and feature_names must match")

    df_imp = pd.DataFrame(
        {
            "feature": list(feature_names),
            "importance_mean": importances_mean.astype(float),
            "importance_std": importances_std.astype(float),
        }
    )
    df_imp = df_imp.sort_values("importance_mean", ascending=False).reset_index(drop=True)
    return df_imp
