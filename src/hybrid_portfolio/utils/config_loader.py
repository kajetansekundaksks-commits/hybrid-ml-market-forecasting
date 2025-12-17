"""
Helper for loading YAML configuration files and validating project settings.
Used across pipelines to ensure consistent parameters.
"""
from pathlib import Path
from typing import Any, Dict
import yaml


def load_config(path: str | Path) -> Dict[str, Any]:
    """
    Loads a YAML configuration file into a Python dictionary.

    Parameters
    ----------
    path : str | Path
        Path to the .yaml file.

    Returns
    -------
    dict
        Configuration dictionary.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        cfg: Dict[str, Any] = yaml.safe_load(f)

    return cfg