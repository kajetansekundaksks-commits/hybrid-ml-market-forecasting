"""
Ensemble Backtest v1

Description:
------------
This module implements the first ensemble-based trading strategy designed to
enhance the behaviour of the final XGBoost models (regression + classification)
without retraining them. The idea is to apply a more selective decision logic
based on:

1. Extreme predicted returns (upper/lower percentiles),
2. High-confidence classification probabilities.

Compared to `backtest_final_models.py`, which uses simple probability thresholds
(e.g. p_up >= 0.55 for long, <= 0.45 for short), this ensemble version only
opens positions when both signals strongly agree:

    * LONG  → classification probability >= 0.60
               AND predicted return in the upper percentile
    * SHORT → classification probability <= 0.40
               AND predicted return in the lower percentile
    * FLAT  → otherwise (signal not strong enough)

Purpose:
--------
The goal is to:
* reduce noise-driven trades,
* increase hit ratio,
* improve risk-adjusted metrics (Sharpe, max drawdown),
* evaluate whether selective signal filtering provides a more robust system.

Output:
-------
The backtest results are stored in:

    logs/backtest_ensemble_v1_results.json

This file contains:
* total return
* annualized return
* volatility
* Sharpe ratio
* max drawdown
* hit ratio
* number of trades
* number of active trades
* timestamp
"""

from pathlib import Path
import json
from datetime import datetime

import numpy as np
import pandas as pd
from xgboost import XGBRegressor, XGBClassifier


DATA_PATH = Path("data/processed/thesis_features_reduced.parquet")
MODEL_DIR = Path("models/final")
LOGS_DIR = Path("logs")
LOGS_DIR.mkdir(exist_ok=True, parents=True)
RESULTS_PATH = LOGS_DIR / "backtest_ensemble_v1_results.json"
BT_DIR = Path("data/backtests")
BT_DIR.mkdir(parents=True, exist_ok=True)

def compute_max_drawdown(equity: pd.Series) -> float:
    """Compute max drawdown from equity curve."""
    rolling_max = equity.cummax()
    drawdown = equity / rolling_max - 1.0
    return float(drawdown.min())


def run_backtest_ensemble_v1():
    # -------------------------------------------------------
    # 1) Load data
    # -------------------------------------------------------
    print("[ENS1] Loading reduced dataset...")
    df = pd.read_parquet(DATA_PATH).dropna()

    X = df.drop(columns=["target_return_7d", "target_direction_7d"])
    y_ret = df["target_return_7d"]

    # Out-of-sample: last 20% danych
    split_idx = int(len(df) * 0.8)
    X_test = X.iloc[split_idx:]
    y_ret_test = y_ret.iloc[split_idx:]
    idx_test = X_test.index

    print(f"[ENS1] Test set size: {len(X_test)} observations")

    # -------------------------------------------------------
    # 2) Load final models
    # -------------------------------------------------------
    reg_model_path = MODEL_DIR / "xgb_reg_final.json"
    cls_model_path = MODEL_DIR / "xgb_cls_final.json"

    print("[ENS1] Loading final XGBoost models...")
    reg_model = XGBRegressor()
    reg_model.load_model(str(reg_model_path))

    cls_model = XGBClassifier()
    cls_model.load_model(str(cls_model_path))

    # -------------------------------------------------------
    # 3) Predictions
    # -------------------------------------------------------
    print("[ENS1] Generating predictions on test set...")
    pred_ret = reg_model.predict(X_test)
    pred_proba = cls_model.predict_proba(X_test)[:, 1]  # p_up

    # -------------------------------------------------------
    # 4) Ensemble 1: mocne sygnały tylko
    # -------------------------------------------------------
    # Ustalmy percentyle dla przewidywanego zwrotu:
    ret_hi = np.quantile(pred_ret, 0.7)   # górne 30% predykcji
    ret_lo = np.quantile(pred_ret, 0.3)   # dolne 30% predykcji

    print(f"[ENS1] ret_lo (30% quantile): {ret_lo:.5f}")
    print(f"[ENS1] ret_hi (70% quantile): {ret_hi:.5f}")

    # Reguła:
    # LONG:  p_up >= 0.60 AND pred_ret >= ret_hi
    # SHORT: p_up <= 0.40 AND pred_ret <= ret_lo
    # FLAT:  w przeciwnym razie

    long_mask = (pred_proba >= 0.60) & (pred_ret >= ret_hi)
    short_mask = (pred_proba <= 0.40) & (pred_ret <= ret_lo)

    positions = np.zeros(len(X_test), dtype=float)
    positions[long_mask] = 1.0
    positions[short_mask] = -1.0

    realized_ret = y_ret_test.values
    strat_ret = positions * realized_ret

    # -------------------------------------------------------
    # 5) Backtest DataFrame
    # -------------------------------------------------------
    bt = pd.DataFrame(
        {
            "pred_return": pred_ret,
            "pred_proba": pred_proba,
            "position": positions,
            "realized_return_7d": realized_ret,
            "strategy_return_7d": strat_ret,
        },
        index=idx_test,
    )
    bt.to_parquet(BT_DIR / "bt_ensemble_v1.parquet")
    # -------------------------------------------------------
    # 6) Equity curve & metrics
    # -------------------------------------------------------
    equity = (1.0 + bt["strategy_return_7d"]).cumprod()
    total_return = float(equity.iloc[-1] - 1.0)

    n_trades = len(bt)
    approx_years = (n_trades * 7) / 252.0
    approx_years = max(approx_years, 1e-6)

    annualized_return = float(equity.iloc[-1] ** (1.0 / approx_years) - 1.0)

    period_vol = float(bt["strategy_return_7d"].std())
    annualized_vol = float(period_vol * np.sqrt(252.0 / 7.0)) if period_vol > 0 else 0.0

    sharpe = annualized_return / annualized_vol if annualized_vol > 0 else 0.0

    max_dd = compute_max_drawdown(equity)

    active_trades = bt[bt["position"] != 0]
    if len(active_trades) > 0:
        hit_ratio = float((active_trades["strategy_return_7d"] > 0).mean())
    else:
        hit_ratio = 0.0

    metrics = {
        "total_return": total_return,
        "annualized_return": annualized_return,
        "annualized_volatility": annualized_vol,
        "sharpe_ratio": sharpe,
        "max_drawdown": max_dd,
        "hit_ratio": hit_ratio,
        "n_trades": int(n_trades),
        "n_active_trades": int(len(active_trades)),
    }

    print("[ENS1] Backtest metrics:")
    print(metrics)

    result = {
        "timestamp": datetime.now().isoformat(),
        "metrics": metrics,
    }

    with open(RESULTS_PATH, "w") as f:
        json.dump(result, f, indent=4)

    print("[ENS1] Results saved to:", RESULTS_PATH)


if __name__ == "__main__":
    run_backtest_ensemble_v1()
