"""
Compare transaction costs impact on Ensemble strategies v1/v2/v3.

Cost model:
- Costs are applied based on turnover (change in position):
  cost_t = cost_rate * abs(pos_t - pos_{t-1})
- cost_rate is expressed as decimal, e.g. 10 bps = 0.0010

We evaluate on the same out-of-sample (last 20% of rows).
Results saved to: logs/backtest_costs_compare.json
"""

from __future__ import annotations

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
OUT_PATH = LOGS_DIR / "backtest_costs_compare.json"


# -----------------------
# Shared helpers
# -----------------------

def compute_max_drawdown(equity: pd.Series) -> float:
    rolling_max = equity.cummax()
    drawdown = equity / rolling_max - 1.0
    return float(drawdown.min())


def apply_turnover_costs(positions: np.ndarray, cost_rate: float) -> tuple[np.ndarray, dict]:
    """
    Apply turnover-based costs:
      cost_t = cost_rate * abs(pos_t - pos_{t-1})
    Returns:
      costs array and a small turnover summary
    """
    pos = np.asarray(positions, dtype=float)
    prev = np.r_[0.0, pos[:-1]]
    turnover = np.abs(pos - prev)
    costs = cost_rate * turnover

    n_trades = int(np.sum(turnover > 0))
    avg_turnover = float(np.mean(turnover))
    total_cost = float(np.sum(costs))

    info = {
        "n_position_changes": n_trades,
        "avg_turnover": avg_turnover,
        "total_cost_sum": total_cost,
        "cost_rate": float(cost_rate),
    }
    return costs, info


def compute_metrics(net_returns_7d: pd.Series, positions: np.ndarray) -> dict:
    equity = (1.0 + net_returns_7d).cumprod()
    total_return = float(equity.iloc[-1] - 1.0)

    n_periods = len(net_returns_7d)
    approx_years = (n_periods * 7) / 252.0
    approx_years = max(approx_years, 1e-6)

    annualized_return = float(equity.iloc[-1] ** (1.0 / approx_years) - 1.0)

    period_vol = float(net_returns_7d.std())
    annualized_vol = float(period_vol * np.sqrt(252.0 / 7.0)) if period_vol > 0 else 0.0

    sharpe = annualized_return / annualized_vol if annualized_vol > 0 else 0.0
    max_dd = compute_max_drawdown(equity)

    active = positions != 0
    hit_ratio = float((net_returns_7d[active] > 0).mean()) if np.any(active) else 0.0

    return {
        "total_return": total_return,
        "annualized_return": annualized_return,
        "annualized_volatility": annualized_vol,
        "sharpe_ratio": sharpe,
        "max_drawdown": max_dd,
        "hit_ratio": hit_ratio,
        "n_trades": int(n_periods),
        "n_active_trades": int(np.sum(active)),
        "avg_abs_position_active": float(np.mean(np.abs(positions[active]))) if np.any(active) else 0.0,
    }


# -----------------------
# Strategy definitions (positions)
# -----------------------

def positions_v1(pred_ret: np.ndarray, p_up: np.ndarray) -> np.ndarray:
    # v1: hard selection, binary positions
    ret_hi = np.quantile(pred_ret, 0.7)
    ret_lo = np.quantile(pred_ret, 0.3)

    long_mask = (p_up >= 0.60) & (pred_ret >= ret_hi)
    short_mask = (p_up <= 0.40) & (pred_ret <= ret_lo)

    pos = np.zeros(len(pred_ret), dtype=float)
    pos[long_mask] = 1.0
    pos[short_mask] = -1.0
    return pos


def positions_v2(pred_ret: np.ndarray, p_up: np.ndarray) -> np.ndarray:
    # v2: continuous exposure in tails, proportional sizing
    confidence = np.abs(p_up - 0.5) * 2.0
    raw_signal = pred_ret * confidence

    sig_hi = np.quantile(raw_signal, 0.7)
    sig_lo = np.quantile(raw_signal, 0.3)

    mask = (raw_signal >= sig_hi) | (raw_signal <= sig_lo)

    pos = np.zeros(len(raw_signal), dtype=float)
    if np.any(mask):
        max_abs = float(np.max(np.abs(raw_signal[mask])))
        if max_abs > 0:
            pos[mask] = raw_signal[mask] / max_abs
            pos = np.clip(pos, -1.0, 1.0)
    return pos


def positions_v3(pred_ret: np.ndarray, p_up: np.ndarray) -> np.ndarray:
    # v3: selective + continuous sizing + min exposure
    Q_LOW, Q_HIGH = 0.3, 0.7
    P_LOW, P_HIGH = 0.40, 0.60
    MIN_POS, MAX_POS = 0.30, 1.00

    ret_lo = np.quantile(pred_ret, Q_LOW)
    ret_hi = np.quantile(pred_ret, Q_HIGH)

    long_mask = (pred_ret >= ret_hi) & (p_up >= P_HIGH)
    short_mask = (pred_ret <= ret_lo) & (p_up <= P_LOW)

    # blend strength from return magnitude + classifier confidence
    ret_strength = np.abs(pred_ret) / (np.max(np.abs(pred_ret)) + 1e-8)
    prob_strength = np.abs(p_up - 0.5) * 2.0
    confidence = 0.5 * ret_strength + 0.5 * prob_strength
    confidence = np.clip(confidence, 0.0, 1.0)

    size = np.maximum(MIN_POS, confidence)
    size = np.minimum(size, MAX_POS)

    pos = np.zeros(len(pred_ret), dtype=float)
    pos[long_mask] = size[long_mask]
    pos[short_mask] = -size[short_mask]
    return pos


# -----------------------
# Main pipeline
# -----------------------

def run_compare(cost_bps: float = 10.0) -> None:
    """
    cost_bps: total one-way cost in basis points per unit turnover.
              Example: 10 bps => cost_rate=0.0010
    """
    cost_rate = float(cost_bps) / 10000.0

    print("[COSTS] Loading reduced dataset...")
    df = pd.read_parquet(DATA_PATH).dropna()

    X = df.drop(columns=["target_return_7d", "target_direction_7d"])
    y_ret = df["target_return_7d"]

    split_idx = int(len(df) * 0.8)
    X_test = X.iloc[split_idx:]
    y_test = y_ret.iloc[split_idx:]
    idx_test = X_test.index

    print(f"[COSTS] Test set size: {len(X_test)} observations")
    print(f"[COSTS] Cost model: turnover * {cost_bps:.2f} bps (cost_rate={cost_rate:.6f})")

    print("[COSTS] Loading final models...")
    reg = XGBRegressor()
    reg.load_model(str(MODEL_DIR / "xgb_reg_final.json"))

    cls = XGBClassifier()
    cls.load_model(str(MODEL_DIR / "xgb_cls_final.json"))

    print("[COSTS] Predicting...")
    pred_ret = reg.predict(X_test)
    p_up = cls.predict_proba(X_test)[:, 1]

    realized = y_test.values

    strategies = {
        "v1": positions_v1(pred_ret, p_up),
        "v2": positions_v2(pred_ret, p_up),
        "v3": positions_v3(pred_ret, p_up),
    }

    results: dict = {
        "timestamp": datetime.now().isoformat(),
        "cost_bps": float(cost_bps),
        "cost_rate": float(cost_rate),
        "oos_size": int(len(X_test)),
        "strategies": {},
    }

    for name, pos in strategies.items():
        gross = pd.Series(pos * realized, index=idx_test, name="gross_return_7d")
        costs, cost_info = apply_turnover_costs(pos, cost_rate=cost_rate)
        net = pd.Series(gross.values - costs, index=idx_test, name="net_return_7d")

        metrics_gross = compute_metrics(gross, pos)
        metrics_net = compute_metrics(net, pos)

        results["strategies"][name] = {
            "turnover_costs": cost_info,
            "gross_metrics": metrics_gross,
            "net_metrics": metrics_net,
        }

        print(f"[COSTS] Done: {name} | net_sharpe={metrics_net['sharpe_ratio']:.3f} | net_total={metrics_net['total_return']:.3f}")

    with open(OUT_PATH, "w") as f:
        json.dump(results, f, indent=4)

    print("[COSTS] Saved:", OUT_PATH)


if __name__ == "__main__":
    # You can tweak this value:
    # 5 bps, 10 bps, 20 bps ... (one-way per unit turnover)
    run_compare(cost_bps=10.0)
