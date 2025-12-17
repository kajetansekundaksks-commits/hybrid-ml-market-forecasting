"""
Ensemble Backtest v2

Strategy description:
- Uses final tuned XGBoost models (regression + classification).
- Combines predicted return magnitude with classifier confidence.
- Applies percentile-based filtering to trade only the strongest signals.
- Uses dynamic position sizing proportional to signal strength.

Improvements vs Ensemble v1:
- Continuous position sizing instead of binary positions.
- Explicit confidence weighting of regression output.
- Reduced trading in low-information regions.

Results are saved to:
logs/backtest_ensemble_v2_results.json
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
RESULTS_PATH = LOGS_DIR / "backtest_ensemble_v2_results.json"
BT_DIR = Path("data/backtests")
BT_DIR.mkdir(parents=True, exist_ok=True)

def compute_max_drawdown(equity: pd.Series) -> float:
    """Compute max drawdown from equity curve."""
    rolling_max = equity.cummax()
    drawdown = equity / rolling_max - 1.0
    return float(drawdown.min())


def run_backtest_ensemble_v2(
    q_low: float = 0.30,
    q_high: float = 0.70,
) -> None:
    # -------------------------------------------------------
    # 1) Load data
    # -------------------------------------------------------
    print("[ENS2] Loading reduced dataset...")
    df = pd.read_parquet(DATA_PATH).dropna()

    X = df.drop(columns=["target_return_7d", "target_direction_7d"])
    y_ret = df["target_return_7d"]

    # Out-of-sample: last 20% of observations
    split_idx = int(len(df) * 0.8)
    X_test = X.iloc[split_idx:]
    y_ret_test = y_ret.iloc[split_idx:]
    idx_test = X_test.index

    print(f"[ENS2] Test set size: {len(X_test)} observations")

    # -------------------------------------------------------
    # 2) Load final models
    # -------------------------------------------------------
    reg_model_path = MODEL_DIR / "xgb_reg_final.json"
    cls_model_path = MODEL_DIR / "xgb_cls_final.json"

    print("[ENS2] Loading final XGBoost models...")
    reg_model = XGBRegressor()
    reg_model.load_model(str(reg_model_path))

    cls_model = XGBClassifier()
    cls_model.load_model(str(cls_model_path))

    # -------------------------------------------------------
    # 3) Predictions
    # -------------------------------------------------------
    print("[ENS2] Generating predictions on test set...")
    pred_ret = reg_model.predict(X_test)
    pred_proba = cls_model.predict_proba(X_test)[:, 1]  # p_up

    # -------------------------------------------------------
    # 4) Ensemble v2 signal: confidence-weighted predicted return
    # -------------------------------------------------------
    # confidence in [0, 1]
    confidence = np.abs(pred_proba - 0.5) * 2.0
    raw_signal = pred_ret * confidence

    sig_hi = float(np.quantile(raw_signal, q_high))
    sig_lo = float(np.quantile(raw_signal, q_low))

    print(f"[ENS2] signal_lo ({int(q_low*100)}% quantile): {sig_lo:.6f}")
    print(f"[ENS2] signal_hi ({int(q_high*100)}% quantile): {sig_hi:.6f}")

    # trade only strong signals (tails)
    signal_mask = (raw_signal >= sig_hi) | (raw_signal <= sig_lo)

    positions = np.zeros(len(raw_signal), dtype=float)

    if np.any(signal_mask):
        max_abs_signal = float(np.max(np.abs(raw_signal[signal_mask])))
        if max_abs_signal > 0:
            # position sizing proportional to signal strength
            positions[signal_mask] = raw_signal[signal_mask] / max_abs_signal
            positions = np.clip(positions, -1.0, 1.0)

    realized_ret = y_ret_test.values
    strat_ret = positions * realized_ret

    # -------------------------------------------------------
    # 5) Backtest DataFrame
    # -------------------------------------------------------
    bt = pd.DataFrame(
        {
            "pred_return": pred_ret,
            "pred_proba": pred_proba,
            "confidence": confidence,
            "raw_signal": raw_signal,
            "position": positions,
            "realized_return_7d": realized_ret,
            "strategy_return_7d": strat_ret,
        },
        index=idx_test,
    )
    bt.to_parquet(BT_DIR / "bt_ensemble_v2.parquet")
    # -------------------------------------------------------
    # 6) Equity curve & metrics
    # -------------------------------------------------------
    equity = (1.0 + bt["strategy_return_7d"]).cumprod()
    total_return = float(equity.iloc[-1] - 1.0)

    n_periods = len(bt)
    approx_years = (n_periods * 7) / 252.0
    approx_years = max(approx_years, 1e-6)

    annualized_return = float(equity.iloc[-1] ** (1.0 / approx_years) - 1.0)

    period_vol = float(bt["strategy_return_7d"].std())
    annualized_vol = float(period_vol * np.sqrt(252.0 / 7.0)) if period_vol > 0 else 0.0

    sharpe = annualized_return / annualized_vol if annualized_vol > 0 else 0.0
    max_dd = compute_max_drawdown(equity)

    active_trades = bt[bt["position"] != 0]
    if len(active_trades) > 0:
        hit_ratio = float((active_trades["strategy_return_7d"] > 0).mean())
        avg_abs_position = float(np.mean(np.abs(active_trades["position"])))
    else:
        hit_ratio = 0.0
        avg_abs_position = 0.0

    metrics = {
        "total_return": total_return,
        "annualized_return": annualized_return,
        "annualized_volatility": annualized_vol,
        "sharpe_ratio": sharpe,
        "max_drawdown": max_dd,
        "hit_ratio": hit_ratio,
        "n_trades": int(n_periods),
        "n_active_trades": int(len(active_trades)),
        "avg_abs_position_active": avg_abs_position,
        "q_low": q_low,
        "q_high": q_high,
        "signal_lo": sig_lo,
        "signal_hi": sig_hi,
    }

    print("[ENS2] Backtest metrics:")
    print(metrics)

    result = {
        "timestamp": datetime.now().isoformat(),
        "metrics": metrics,
    }

    with open(RESULTS_PATH, "w") as f:
        json.dump(result, f, indent=4)

    print("[ENS2] Results saved to:", RESULTS_PATH)


if __name__ == "__main__":
    run_backtest_ensemble_v2()
