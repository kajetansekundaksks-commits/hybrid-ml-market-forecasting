import pandas as pd
import numpy as np

def compute_metrics(equity_curve: pd.Series) -> dict:
    """
    Compute performance metrics from an equity curve.
    """
    returns = equity_curve.pct_change().dropna()

    total_return = equity_curve.iloc[-1] - 1
    annualized_return = (equity_curve.iloc[-1]) ** (252 / len(equity_curve)) - 1

    annualized_vol = returns.std() * np.sqrt(252)
    sharpe = annualized_return / annualized_vol if annualized_vol > 0 else np.nan

    # Max Drawdown
    roll_max = equity_curve.cummax()
    drawdown = (equity_curve - roll_max) / roll_max
    max_dd = drawdown.min()

    hit_ratio = (returns > 0).mean()

    return {
        "total_return": float(total_return),
        "annualized_return": float(annualized_return),
        "annualized_volatility": float(annualized_vol),
        "sharpe_ratio": float(sharpe),
        "max_drawdown": float(max_dd),
        "hit_ratio": float(hit_ratio)
    }


def run_backtest(pred_proba: pd.Series, future_returns: pd.Series) -> dict:
    """
    pred_proba: pd.Series predicted probability (aligned by date)
    future_returns: pd.Series actual next-day returns
    
    Returns dict with:
    - position series
    - equity curve
    - metrics
    """

    # Trading rules
    position = pd.Series(0, index=pred_proba.index)
    position[pred_proba > 0.55] = 1
    position[pred_proba < 0.45] = -1

    # Compute equity curve
    equity = (1 + position * future_returns).cumprod()

    metrics = compute_metrics(equity)

    return {
        "position": position,
        "equity": equity,
        "metrics": metrics
    }
