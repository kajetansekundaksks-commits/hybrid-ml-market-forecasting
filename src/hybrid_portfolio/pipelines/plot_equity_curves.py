"""
Plot equity curves for ensemble strategies v1/v2/v3 under transaction costs.

Assumptions:
- You already have logs with per-period strategy returns or can reconstruct equity
  from saved backtest artifacts. If your current backtests only save summary metrics,
  we will load the per-period returns from the backtest dataframe saved as parquet/csv
  (recommended), otherwise we will extend backtests to save them.

This script expects:
- logs/backtest_ensemble_v1_results.json
- logs/backtest_ensemble_v2_results.json
- logs/backtest_ensemble_v3_results.json
- logs/backtest_costs_bps5.json (or similar consolidated file) OPTIONAL

If you currently only have summary JSON (metrics only), run the "save_bt_frame=True"
version of each backtest (next step) so we can plot true equity curves.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


LOGS_DIR = Path("logs")
DATA_DIR = Path("data/backtests")
PLOTS_DIR = LOGS_DIR / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

# If you have saved per-period backtest frames, put them here:
BT_FRAMES = {
    "v1": DATA_DIR / "bt_ensemble_v1.parquet",
    "v2": DATA_DIR / "bt_ensemble_v2.parquet",
    "v3": DATA_DIR / "bt_ensemble_v3.parquet",
}

# If your backtests didn’t save frames yet, this script will tell you what to add.
COST_BPS_LIST = [5, 10, 20]


def equity_from_returns(ret: pd.Series) -> pd.Series:
    return (1.0 + ret.fillna(0.0)).cumprod()


def apply_costs(position: pd.Series, realized_ret: pd.Series, cost_rate: float) -> pd.Series:
    """
    Simple turnover-based costs:
    cost_t = cost_rate * abs(pos_t - pos_{t-1})
    net_ret_t = pos_t * realized_ret_t - cost_t
    """
    pos = position.fillna(0.0).astype(float)
    pos_prev = pos.shift(1).fillna(0.0)
    turnover = (pos - pos_prev).abs()
    costs = cost_rate * turnover
    net_ret = pos * realized_ret.fillna(0.0) - costs
    return net_ret


def load_bt_frame(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing backtest frame: {path}\n"
            "Fix: update each backtest to save its per-period dataframe to parquet.\n"
            "We will do that next if needed."
        )
    df = pd.read_parquet(path)
    return df


def plot_equity_curves_for_cost(bps: float) -> None:
    cost_rate = bps / 10_000.0  # e.g. 10 bps = 0.001

    curves: Dict[str, Tuple[pd.Series, pd.Series]] = {}

    for name, frame_path in BT_FRAMES.items():
        bt = load_bt_frame(frame_path)

        # Expected columns in bt frame:
        # - position
        # - realized_return_7d (or realized_return)
        # - strategy_return_7d (gross) (optional)
        if "position" not in bt.columns:
            raise KeyError(f"{name} frame missing 'position' column.")
        if "realized_return_7d" in bt.columns:
            realized = bt["realized_return_7d"]
        elif "realized_return" in bt.columns:
            realized = bt["realized_return"]
        else:
            raise KeyError(f"{name} frame missing realized return column.")

        # Gross strategy return
        if "strategy_return_7d" in bt.columns:
            gross_ret = bt["strategy_return_7d"]
        elif "strategy_return" in bt.columns:
            gross_ret = bt["strategy_return"]
        else:
            gross_ret = bt["position"].astype(float) * realized.astype(float)

        net_ret = apply_costs(bt["position"], realized, cost_rate)

        gross_eq = equity_from_returns(gross_ret)
        net_eq = equity_from_returns(net_ret)

        curves[name] = (gross_eq, net_eq)

    # ---- Plot ----
    plt.figure()
    for name, (gross_eq, _) in curves.items():
        plt.plot(gross_eq.values, label=f"{name.upper()} gross")
    plt.title(f"Equity curves (gross) - cost={bps:.0f} bps")
    plt.xlabel("OOS step")
    plt.ylabel("Equity")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / f"equity_gross_bps{int(bps)}.png", dpi=160)
    plt.close()

    plt.figure()
    for name, (_, net_eq) in curves.items():
        plt.plot(net_eq.values, label=f"{name.upper()} net")
    plt.title(f"Equity curves (net) - cost={bps:.0f} bps")
    plt.xlabel("OOS step")
    plt.ylabel("Equity")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / f"equity_net_bps{int(bps)}.png", dpi=160)
    plt.close()

    print(f"[PLOT] Saved plots for {bps} bps to: {PLOTS_DIR}")


def main():
    # Smoke check: do we even have the frames?
    missing = [k for k, p in BT_FRAMES.items() if not p.exists()]
    if missing:
        print("[PLOT] Missing backtest frames for:", missing)
        print("[PLOT] Next step: update v1/v2/v3 backtests to save bt dataframe to parquet.")
        return

    for bps in COST_BPS_LIST:
        plot_equity_curves_for_cost(bps)


if __name__ == "__main__":
    main()
