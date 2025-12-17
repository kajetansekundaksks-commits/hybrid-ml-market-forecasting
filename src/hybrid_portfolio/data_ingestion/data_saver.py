"""
Utility module for saving and loading raw or processed datasets.
Ensures a consistent storage format (CSV/Parquet) across the project.
"""
from pathlib import Path
import pandas as pd


def save_dataframe(df: pd.DataFrame, path: str | Path) -> None:
    """
    Saves a DataFrame to disk as Parquet or CSV depending on file extension.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to save.
    path : str | Path
        Target filepath. Must end with .parquet or .csv.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.suffix == ".parquet":
        df.to_parquet(path)
    elif path.suffix == ".csv":
        df.to_csv(path, index=True)
    else:
        raise ValueError(f"Unsupported file extension: {path.suffix}. Use .parquet or .csv.")