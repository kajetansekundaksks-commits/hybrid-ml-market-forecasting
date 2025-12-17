"""
Ensemble Backtest v4
Regime-aware strategy (trend filter)

Key features:
- Uses final tuned XGBoost models (regression + classification)
- Trades only on strong signals (quantile + probability filter)
- Applies a trend regime filter:
    * LONG trades only when trend_regime == +1
    * SHORT trades only when trend_regime == -1
- Continuous position sizing with min/max exposure bounds
- Saves a full per-period backtest frame for plotting & cost analysis

Outputs:
- logs/backtest_ensemble_v4_results.json
- data/backtests/bt_ensemble_v4.parquet
"""

from __future__ import annotations

from pathlib import Path
import json
from datetime import datetime

import numpy as np
import pandas as pd
from xgboost import XGBRegressor, XGBClassifier


# ==============================
# Paths
# ==============================
DATA_PATH = Path("data/processed/thesis_features_with_trend_regime.parquet")
MODEL_DIR = Path("models/final")
LOGS_DIR = Path("logs")
LOGS_DIR.mkdir(exist_ok=True, parents=True)

BT_DIR = Path("data/backtests")
BT_DIR.mkdir(parents=True, exist_ok=True)

RESULTS_PATH = LOGS_DIR / "backtest_ensemble_v4_results.json"
BT_FRAME_PATH = BT_DIR / "bt_ensemble_v4.parquet"


# ==============================
# Parameters (v4)
# ==============================
Q_LOW = 0.30
Q_HIGH = 0.70

P_LOW = 0.40
P_HIGH = 0.60

MIN_POSITION = 0.30
MAX_POSITION = 1.00


def compute_max_drawdown(equity: pd.Series) -> float:
    rolling_max = equity.cummax()
    drawdown = equity / rolling_max - 1.0
    return float(drawdown.min())


def run_backtest_ensemble_v4() -> None:
    # --------------------------------------------------
    # 1) Load data
    # --------------------------------------------------
    print("[ENS4] Loading dataset with trend regime...")
    df = pd.read_parquet(DATA_PATH).dropna()

    required_cols = ["target_return_7d", "target_direction_7d", "trend_regime"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise KeyError(f"[ENS4] Missing required columns in dataset: {missing}")

    # features used by FINAL models (must match training)
    FINAL_FEATURES = [
    "return_mean_5", "return_mean_10", "return_mean_20", "return_mean_60",
    "macd_slow", "macd", "macd_signal",
    "ema_10", "ema_20",
    "sma_20", "sma_50",
    "volatility_10", "volatility_60",
    "atr", "garch_vol",
    "close_max_5", "close_max_20", "close_max_60",
    "close_min_5", "close_min_20", "close_min_60",
    "bb_upper", "bb_lower", "bb_mid",
    "return_simple",
    ]

    # X only with the original final-model features
    X = df[FINAL_FEATURES].copy()

    y_ret = df["target_return_7d"]
    regime = df["trend_regime"].astype(int)
    # Keep regime aligned with X rows
    regime = df["trend_regime"].astype(int)

    # OOS: last 20%
    split_idx = int(len(df) * 0.8)
    X_test = X.iloc[split_idx:]
    y_test = y_ret.iloc[split_idx:]
    regime_test = regime.iloc[split_idx:]
    idx_test = X_test.index

    print(f"[ENS4] Test set size: {len(X_test)}")

    # --------------------------------------------------
    # 2) Load final models
    # --------------------------------------------------
    print("[ENS4] Loading final XGBoost models...")

    reg = XGBRegressor()
    reg.load_model(str(MODEL_DIR / "xgb_reg_final.json"))

    cls = XGBClassifier()
    cls.load_model(str(MODEL_DIR / "xgb_cls_final.json"))

    # --------------------------------------------------
    # 3) Predictions
    # --------------------------------------------------
    print("[ENS4] Generating predictions...")
    pred_ret = reg.predict(X_test)
    p_up = cls.predict_proba(X_test)[:, 1]

    # --------------------------------------------------
    # 4) Signal thresholds (quantiles)
    # --------------------------------------------------
    ret_lo = float(np.quantile(pred_ret, Q_LOW))
    ret_hi = float(np.quantile(pred_ret, Q_HIGH))

    print(f"[ENS4] ret_lo ({Q_LOW:.2f}): {ret_lo:.6f}, ret_hi ({Q_HIGH:.2f}): {ret_hi:.6f}")

    # --------------------------------------------------
    # 5) Regime-aware position sizing
    # --------------------------------------------------
    positions = np.zeros(len(X_test), dtype=float)

    # Raw signal masks
    long_signal = (pred_ret >= ret_hi) & (p_up >= P_HIGH)
    short_signal = (pred_ret <= ret_lo) & (p_up <= P_LOW)

    # Regime filter
    long_allowed = (regime_test.values == 1)
    short_allowed = (regime_test.values == -1)

    long_mask = long_signal & long_allowed
    short_mask = short_signal & short_allowed

    # confidence scaling (same idea as v3)
    ret_strength = np.abs(pred_ret) / (np.abs(pred_ret).max() + 1e-8)
    prob_strength = np.abs(p_up - 0.5) * 2.0  # in [0,1]

    confidence = 0.5 * ret_strength + 0.5 * prob_strength
    confidence = np.clip(confidence, 0.0, 1.0)

    pos_size = np.maximum(MIN_POSITION, confidence)
    pos_size = np.minimum(pos_size, MAX_POSITION)

    positions[long_mask] = pos_size[long_mask]
    positions[short_mask] = -pos_size[short_mask]

    # --------------------------------------------------
    # 6) Build backtest frame + equity
    # --------------------------------------------------
    realized = y_test.values.astype(float)
    strat_ret = positions * realized

    bt = pd.DataFrame(
        {
            "pred_return": pred_ret,
            "pred_proba": p_up,
            "trend_regime": regime_test.values,
            "position": positions,
            "realized_return_7d": realized,
            "strategy_return_7d": strat_ret,
            "long_signal": long_signal.astype(int),
            "short_signal": short_signal.astype(int),
            "long_mask": long_mask.astype(int),
            "short_mask": short_mask.astype(int),
        },
        index=idx_test,
    )

    bt.to_parquet(BT_FRAME_PATH)

    equity = (1.0 + bt["strategy_return_7d"]).cumprod()
    total_return = float(equity.iloc[-1] - 1.0)

    n_periods = len(bt)
    approx_years = max((n_periods * 7) / 252.0, 1e-6)
    annualized_return = float(equity.iloc[-1] ** (1.0 / approx_years) - 1.0)

    vol = float(bt["strategy_return_7d"].std())
    annualized_vol = float(vol * np.sqrt(252.0 / 7.0)) if vol > 0 else 0.0

    sharpe = annualized_return / annualized_vol if annualized_vol > 0 else 0.0
    max_dd = compute_max_drawdown(equity)

    active = bt["position"] != 0
    hit_ratio = float((bt.loc[active, "strategy_return_7d"] > 0).mean()) if active.any() else 0.0

    metrics = {
        "total_return": total_return,
        "annualized_return": annualized_return,
        "annualized_volatility": annualized_vol,
        "sharpe_ratio": float(sharpe),
        "max_drawdown": max_dd,
        "hit_ratio": hit_ratio,
        "n_trades": int(n_periods),
        "n_active_trades": int(active.sum()),
        "avg_abs_position_active": float(bt.loc[active, "position"].abs().mean()) if active.any() else 0.0,
        "q_low": Q_LOW,
        "q_high": Q_HIGH,
        "p_low": P_LOW,
        "p_high": P_HIGH,
        "ret_lo": ret_lo,
        "ret_hi": ret_hi,
    }

    print("[ENS4] Backtest metrics:")
    print(metrics)

    result = {
        "timestamp": datetime.now().isoformat(),
        "metrics": metrics,
    }

    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=4)

    print("[ENS4] Results saved to:", RESULTS_PATH)
    print("[ENS4] Backtest frame saved to:", BT_FRAME_PATH)


if __name__ == "__main__":
    run_backtest_ensemble_v4()
