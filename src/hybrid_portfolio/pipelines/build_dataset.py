"""
Dataset builder for ML models.

Loads processed features, cleans data, selects predictors and targets,
and performs a time-based train/test split.
"""

import pandas as pd
from pathlib import Path


def load_processed_dataset(path: str | Path) -> pd.DataFrame:
    """Loads the processed feature dataset."""
    return pd.read_parquet(path)


def prepare_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cleans NaNs and sorts the dataset properly by (date, ticker).
    """

    df = df.copy()
    df = df.sort_index()

    # Drop rows with NaNs created by rolling windows or target shift
    df = df.dropna()

    return df


def build_feature_matrix(df: pd.DataFrame):
    """
    Splits dataset into:
    - X: feature matrix
    - y_reg: regression target (future return)
    - y_class: classification target (direction)
    """

    df = df.copy()

    # Identify target names dynamically
    target_reg = [col for col in df.columns if col.startswith("target_return")][0]
    target_class = [col for col in df.columns if col.startswith("target_direction")][0]

    # Raw OHLCV columns to exclude
    exclude = {
        "open", "high", "low", "close",
        "adj_close", "volume",
        target_reg, target_class,
    }

    # Feature columns = all except excluded ones
    feature_cols = [c for c in df.columns if c not in exclude]

    X = df[feature_cols]
    y_reg = df[target_reg]
    y_class = df[target_class]

    return X, y_reg, y_class, feature_cols


def time_split(X, y_reg, y_class, train_ratio=0.8):
    """
    Performs a chronological train/test split.
    """

    n = len(X)
    split_idx = int(n * train_ratio)

    X_train = X.iloc[:split_idx]
    X_test = X.iloc[split_idx:]

    y_reg_train = y_reg.iloc[:split_idx]
    y_reg_test = y_reg.iloc[split_idx:]

    y_class_train = y_class.iloc[:split_idx]
    y_class_test = y_class.iloc[split_idx:]

    return X_train, X_test, y_reg_train, y_reg_test, y_class_train, y_class_test


def build_dataset(processed_path: str | Path, train_ratio=0.8):
    """
    High-level function to build ML-ready dataset.
    """

    df = load_processed_dataset(processed_path)
    df = prepare_dataset(df)

    X, y_reg, y_class, feature_cols = build_feature_matrix(df)

    (
        X_train, X_test,
        y_reg_train, y_reg_test,
        y_class_train, y_class_test
    ) = time_split(X, y_reg, y_class, train_ratio)

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_reg_train": y_reg_train,
        "y_reg_test": y_reg_test,
        "y_class_train": y_class_train,
        "y_class_test": y_class_test,
        "feature_columns": feature_cols
    }