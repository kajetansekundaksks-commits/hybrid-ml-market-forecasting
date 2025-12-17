"""
Backtest final XGBoost models (regression + classification)
using out-of-sample test set (last 20% of data).

- Uses models from: models/final/xgb_reg_final.json, xgb_cls_final.json
- Uses data from: data/processed/thesis_features_reduced.parquet
- Saves metrics to: logs/backtest_final_results.json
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
RESULTS_PATH = LOGS_DIR / "backtest_final_results.json"


# =======================
# Helper: max drawdown
# =======================
def compute_max_drawdown(equity: pd.Series) -> float:
    """Compute max drawdown from equity curve."""
    rolling_max = equity.cummax()
    drawdown = equity / rolling_max - 1.0
    return float(drawdown.min())


def run_backtest_final():
    # -------------------------------------------------------
    # 1) Load data
    # -------------------------------------------------------
    print("[BT FINAL] Loading reduced dataset...")
    df = pd.read_parquet(DATA_PATH).dropna()

    # X features and targets
    X = df.drop(columns=["target_return_7d", "target_direction_7d"])
    y_ret = df["target_return_7d"]
    y_dir = df["target_direction_7d"]  # not używane w metrykach, ale może się przydać

    # Time-based split: last 20% = out-of-sample
    split_idx = int(len(df) * 0.8)
    X_test = X.iloc[split_idx:]
    y_ret_test = y_ret.iloc[split_idx:]
    idx_test = X_test.index

    print(f"[BT FINAL] Test set size: {len(X_test)} observations")

    # -------------------------------------------------------
    # 2) Load final models
    # -------------------------------------------------------
    reg_model_path = MODEL_DIR / "xgb_reg_final.json"
    cls_model_path = MODEL_DIR / "xgb_cls_final.json"

    print("[BT FINAL] Loading final XGBoost models...")
    reg_model = XGBRegressor()
    reg_model.load_model(str(reg_model_path))

    cls_model = XGBClassifier()
    cls_model.load_model(str(cls_model_path))

    # -------------------------------------------------------
    # 3) Generate predictions on test set
    # -------------------------------------------------------
    print("[BT FINAL] Generating predictions on test set...")

    pred_ret = reg_model.predict(X_test)
    pred_proba = cls_model.predict_proba(X_test)[:, 1]

    # -------------------------------------------------------
    # 4) Trading rule: combine regression + classification
    # -------------------------------------------------------
    # Prosta, ale sensowna zasada:
    # - LONG 1.0 jeśli proba >= 0.55 i przewidywany zwrot > 0
    # - SHORT -1.0 jeśli proba <= 0.45 i przewidywany zwrot < 0
    # - FLAT 0.0 w przeciwnym razie

    long_mask = (pred_proba >= 0.55) & (pred_ret > 0)
    short_mask = (pred_proba <= 0.45) & (pred_ret < 0)

    positions = np.zeros(len(X_test), dtype=float)
    positions[long_mask] = 1.0
    positions[short_mask] = -1.0

    # Realized 7-day return (target)
    realized_ret = y_ret_test.values

    # Strategy returns
    strat_ret = positions * realized_ret

    # -------------------------------------------------------
    # 5) Build backtest DataFrame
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

    # -------------------------------------------------------
    # 6) Equity curve & metrics
    # -------------------------------------------------------
    # Equity: start from 1.0, compounding by (1 + strategy_return)
    equity = (1.0 + bt["strategy_return_7d"]).cumprod()

    total_return = float(equity.iloc[-1] - 1.0)

    # Przybliżona liczba "lat" na podstawie 7-dniowego horyzontu
    n_trades = len(bt)
    approx_years = (n_trades * 7) / 252.0
    approx_years = max(approx_years, 1e-6)

    annualized_return = float(equity.iloc[-1] ** (1.0 / approx_years) - 1.0)

    # Volatility – na poziomie 7-dni, annualizacja ~ sqrt(252 / 7)
    period_vol = float(bt["strategy_return_7d"].std())
    annualized_vol = float(period_vol * np.sqrt(252.0 / 7.0)) if period_vol > 0 else 0.0

    sharpe = (
        annualized_return / annualized_vol
        if annualized_vol > 0
        else 0.0
    )

    max_dd = compute_max_drawdown(equity)

    # Hit ratio – tylko tam, gdzie mamy pozycję != 0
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

    # -------------------------------------------------------
    # 7) Save results
    # -------------------------------------------------------
    print("[BT FINAL] Backtest metrics:")
    print(metrics)

    result = {
        "timestamp": datetime.now().isoformat(),
        "metrics": metrics,
    }

    with open(RESULTS_PATH, "w") as f:
        json.dump(result, f, indent=4)

    print("[BT FINAL] Results saved to:", RESULTS_PATH)


if __name__ == "__main__":
    run_backtest_final()
