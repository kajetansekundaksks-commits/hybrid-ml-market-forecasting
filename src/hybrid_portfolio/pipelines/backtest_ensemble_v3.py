"""
Ensemble Backtest v3
Selective Continuous Exposure Strategy

Key features:
- Uses final tuned XGBoost models (regression + classification)
- Trades only on strong signals (quantile + probability filter)
- Continuous position sizing with minimum exposure threshold
- Designed to be robust to transaction costs (next step)
"""

from pathlib import Path
import json
from datetime import datetime

import numpy as np
import pandas as pd
from xgboost import XGBRegressor, XGBClassifier


# ==============================
# Paths
# ==============================
DATA_PATH = Path("data/processed/thesis_features_reduced.parquet")
MODEL_DIR = Path("models/final")
LOGS_DIR = Path("logs")
LOGS_DIR.mkdir(exist_ok=True, parents=True)
BT_DIR = Path("data/backtests")
BT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_PATH = LOGS_DIR / "backtest_ensemble_v3_results.json"


# ==============================
# Parameters (v3)
# ==============================
Q_LOW = 0.3
Q_HIGH = 0.7

P_LOW = 0.40
P_HIGH = 0.60

MIN_POSITION = 0.30   # minimum absolute exposure
MAX_POSITION = 1.00


def compute_max_drawdown(equity: pd.Series) -> float:
    rolling_max = equity.cummax()
    drawdown = equity / rolling_max - 1.0
    return float(drawdown.min())


def run_backtest_ensemble_v3():

    # --------------------------------------------------
    # 1) Load data
    # --------------------------------------------------
    print("[ENS3] Loading reduced dataset...")
    df = pd.read_parquet(DATA_PATH).dropna()

    X = df.drop(columns=["target_return_7d", "target_direction_7d"])
    y_ret = df["target_return_7d"]

    split_idx = int(len(df) * 0.8)
    X_test = X.iloc[split_idx:]
    y_test = y_ret.iloc[split_idx:]
    idx_test = X_test.index

    print(f"[ENS3] Test set size: {len(X_test)}")

    # --------------------------------------------------
    # 2) Load final models
    # --------------------------------------------------
    print("[ENS3] Loading final XGBoost models...")

    reg = XGBRegressor()
    reg.load_model(str(MODEL_DIR / "xgb_reg_final.json"))

    cls = XGBClassifier()
    cls.load_model(str(MODEL_DIR / "xgb_cls_final.json"))

    # --------------------------------------------------
    # 3) Predictions
    # --------------------------------------------------
    print("[ENS3] Generating predictions...")
    pred_ret = reg.predict(X_test)
    p_up = cls.predict_proba(X_test)[:, 1]

    # --------------------------------------------------
    # 4) Signal thresholds
    # --------------------------------------------------
    ret_lo = np.quantile(pred_ret, Q_LOW)
    ret_hi = np.quantile(pred_ret, Q_HIGH)

    print(f"[ENS3] ret_lo: {ret_lo:.6f}, ret_hi: {ret_hi:.6f}")

    # --------------------------------------------------
    # 5) Position sizing
    # --------------------------------------------------
    positions = np.zeros(len(X_test))

    long_mask = (pred_ret >= ret_hi) & (p_up >= P_HIGH)
    short_mask = (pred_ret <= ret_lo) & (p_up <= P_LOW)

    # strength scaling
    ret_strength = np.abs(pred_ret) / (np.abs(pred_ret).max() + 1e-8)
    prob_strength = np.abs(p_up - 0.5) * 2.0

    confidence = 0.5 * ret_strength + 0.5 * prob_strength
    confidence = np.clip(confidence, 0.0, 1.0)

    pos_size = np.maximum(MIN_POSITION, confidence)
    pos_size = np.minimum(pos_size, MAX_POSITION)

    positions[long_mask] = pos_size[long_mask]
    positions[short_mask] = -pos_size[short_mask]

    # --------------------------------------------------
    # 6) Backtest
    # --------------------------------------------------
    bt = pd.DataFrame(
    {
        "pred_return": pred_ret,
        "pred_proba": p_up,
        "position": positions,
        "realized_return_7d": y_test.values,
        "strategy_return_7d": positions * y_test.values,
    },
    index=idx_test,
    )

    # save full backtest frame (needed for plots & cost analysis)
    bt.to_parquet(BT_DIR / "bt_ensemble_v3.parquet")

    equity = (1.0 + bt["strategy_return_7d"]).cumprod()

    total_return = float(equity.iloc[-1] - 1.0)

    n_periods = len(bt["strategy_return_7d"])
    approx_years = (n_periods * 7) / 252.0
    annualized_return = float(equity.iloc[-1] ** (1 / approx_years) - 1)

    vol = bt["strategy_return_7d"].std()
    annualized_vol = float(vol * np.sqrt(252 / 7)) if vol > 0 else 0.0
    sharpe = annualized_return / annualized_vol if annualized_vol > 0 else 0.0

    max_dd = compute_max_drawdown(equity)

    active = positions != 0
    hit_ratio = float((bt["strategy_return_7d"][active] > 0).mean()) if active.any() else 0.0

    metrics = {
        "total_return": total_return,
        "annualized_return": annualized_return,
        "annualized_volatility": annualized_vol,
        "sharpe_ratio": sharpe,
        "max_drawdown": max_dd,
        "hit_ratio": hit_ratio,
        "n_trades": int(n_periods),
        "n_active_trades": int(active.sum()),
        "avg_abs_position_active": float(np.abs(positions[active]).mean()),
        "q_low": Q_LOW,
        "q_high": Q_HIGH,
        "p_low": P_LOW,
        "p_high": P_HIGH,
    }

    print("[ENS3] Backtest metrics:")
    print(metrics)
    
    result = {
        "timestamp": datetime.now().isoformat(),
        "metrics": metrics,
    }

    with open(RESULTS_PATH, "w") as f:
        json.dump(result, f, indent=4)

    print("[ENS3] Results saved to:", RESULTS_PATH)


if __name__ == "__main__":
    run_backtest_ensemble_v3()