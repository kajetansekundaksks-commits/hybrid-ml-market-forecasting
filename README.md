# Hybrid Machine Learning Framework for Financial Market Forecasting

This project presents an end-to-end machine learning framework for financial market forecasting and strategy backtesting.  
The focus is on combining predictive models with realistic trading assumptions, including transaction costs, regime awareness, and ensemble-based decision rules.

The system is designed as a **research-oriented pipeline** rather than a single predictive model.

---

## Disclaimer

This project is for research and educational purposes only.  
It does not constitute financial advice.

---

## Overview

The project implements a hybrid architecture consisting of:

- feature engineering from market price data
- supervised machine learning models (regression & classification)
- ensemble trading strategies
- strict out-of-sample backtesting
- transaction cost analysis
- extensions with news sentiment and market regime detection

All components are modular, reproducible, and designed for empirical research.

---

## Research Questions

This project is guided by the following research questions:

- Can machine learning models trained on engineered financial features generate economically meaningful signals once realistic trading assumptions are applied?
- Does separating prediction from decision-making improve the robustness of trading strategies?
- How sensitive are machine learning-based trading strategies to transaction costs and turnover?
- Can non-numeric information, such as news sentiment, be integrated into quantitative models in a measurable and systematic way?
- Does incorporating market regime information improve risk-adjusted performance?

---

## Key Contributions

The main contributions of this project are:

- An end-to-end, reproducible research pipeline for financial market forecasting, covering data ingestion, feature engineering, model training, backtesting, and evaluation.
- A clear separation between prediction and trading logic, enabling evaluation of models at the portfolio level rather than solely via statistical accuracy metrics.
- A systematic comparison of multiple ensemble trading strategies with different exposure profiles, highlighting trade-offs between aggressiveness, turnover, and robustness.
- Explicit modeling of transaction costs, demonstrating how cost sensitivity can materially alter strategy rankings and conclusions.
- Integration of news sentiment features as an example of incorporating unstructured, non-numeric information into quantitative trading models.
- Incorporation of market regime awareness, illustrating how regime filters can reduce drawdowns at the cost of lower raw returns.

Together, these contributions position the project at the intersection of machine learning, quantitative finance, and applied research methodology.

---

## Motivation

Most academic and retail trading models fail due to:

- overfitting
- ignoring transaction costs
- evaluating performance only on prediction accuracy
- lack of robustness to market regimes

This project addresses these issues by:

- separating prediction from decision-making
- evaluating models via portfolio-level metrics
- explicitly modeling trading costs
- testing multiple ensemble strategies with different risk profiles

---

## Project Structure

hybrid_portfolio/
│
├── src/hybrid_portfolio/
│ ├── pipelines/ # end-to-end pipelines (training, backtesting, tuning)
│ ├── models/ # ML model wrappers and tuning logic
│ ├── features/ # feature engineering modules
│ ├── data_ingestion/ # data and sentiment ingestion
│
├── data/
│ ├── processed/ # processed feature datasets
│ ├── external/ # external data (e.g. news sentiment)
│ └── backtests/ # saved backtest frames (parquet)
│
├── logs/
│ ├── backtest results (JSON)
│ ├── tuning results
│ └── plots/ # equity curves
│
├── models/
│ └── final/ # trained final models
│
├── configs/
│ └── thesis_experiment.yml
│
└── requirements.txt

---

## Installation

pip install -r requirements.txt

---

## Data & Features

The dataset consists of daily financial market data with engineered features including:

- returns (simple, rolling means)

- volatility measures (rolling, GARCH-based)

- trend indicators (SMA, EMA, MACD)

- breakout indicators (rolling highs/lows)

- Bollinger Bands

- pattern-based signals

- news sentiment features (mean, std, count)

- trend regime indicator (bullish / bearish)

Targets:

- 7-day forward return (regression)

- 7-day directional movement (classification)

---

## Configuration

The experiment setup is controlled via a YAML configuration file:

configs/thesis_experiment.yml


This file defines:

the list of financial instruments (tickers)

experiment parameters used across pipelines

dataset construction settings

By modifying this file, the entire pipeline (feature engineering, model training, and backtesting) can be re-run for a different set of assets without changing the source code.

This design separates configuration from implementation and improves reproducibility of research experiments.

---

## Models

The following models are implemented:

- Linear Regression (baseline)

- Logistic Regression (baseline)

- Random Forest

- XGBoost (regression & classification)

- Hyperparameter tuning with Optuna

- Models are evaluated using time-based train/test splits.

- Backtesting Methodology

- Strict out-of-sample evaluation (last 20% of data)

- Strategy returns computed from model-driven trading signals

Portfolio-level performance metrics:

- total return

- annualized return

- volatility

- Sharpe ratio

- maximum drawdown

- hit ratio

Full backtest frames saved for further analysis and visualization

---

## Ensemble Strategies

Multiple ensemble strategies are evaluated:

- V1 – binary exposure based on strong prediction signals

- V2 – continuous exposure scaled by model confidence

- V3 – confidence-weighted exposure with minimum position thresholds

- V4 – regime-aware strategy with trend-based filtering

Each version represents a different trade-off between aggressiveness, turnover, and robustness.

---

## Transaction Costs Analysis

Transaction costs are explicitly modeled using turnover-based costs:

- 5 bps

- 10 bps

- 20 bps

For each ensemble strategy:

- gross vs net performance is evaluated

- sensitivity to trading costs is analyzed

- robustness across cost regimes is compared

---

## Results Summary

Key findings:

- Ensemble strategies outperform single-model baselines

- Aggressive strategies degrade quickly under high transaction costs

- Moderate exposure strategies (V3) show the best robustness

- News sentiment features improve classification stability

- Regime filtering reduces drawdowns but may lower raw returns

Detailed results are available in:

- logs/

- data/backtests/

- logs/plots/

---

## How to Run

# Train baseline models
python -m src.hybrid_portfolio.pipelines.train_ml_models

# Train advanced models
python -m src.hybrid_portfolio.pipelines.train_advanced_models

# Run ensemble backtests
python -m src.hybrid_portfolio.pipelines.backtest_ensemble_v3

# Plot equity curves
python -m src.hybrid_portfolio.pipelines.plot_equity_curves

# Compare transaction costs
python -m src.hybrid_portfolio.pipelines.backtest_costs_compare

---

## Limitations

No intraday data

No slippage modeling beyond proportional transaction costs

Limited universe of assets

No live execution layer

---

## Future Work

Live data ingestion and scheduled retraining

Deployment on cloud infrastructure (e.g. AWS)

Transformer-based NLP sentiment models

Dynamic regime detection

Portfolio-level optimization across assets

Integration with a SQL-based AI asset monitoring system

---