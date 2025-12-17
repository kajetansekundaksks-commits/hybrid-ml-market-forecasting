# Pipeline Overview

This document describes the end-to-end research pipeline implemented in the
Hybrid Machine Learning Framework for Financial Market Forecasting.

The pipeline is designed as a modular, reproducible system that transforms
raw market data into trading signals and evaluates them using realistic
portfolio-level backtesting.

---

## 1. Data Ingestion

The pipeline begins with daily market price data collected for a configurable
set of financial instruments.

- Data source: Yahoo Finance
- Frequency: daily
- Assets: defined in `thesis_experiment.yml`

The configuration file allows the entire experiment to be re-run on a different
asset universe without modifying source code.

---

## 2. Feature Engineering

Raw OHLCV data is transformed into a rich set of numerical features.

### Price-based features
- Simple and log returns
- Rolling mean returns (5, 10, 20, 60 days)
- Rolling volatility measures

### Trend indicators
- Simple Moving Averages (SMA)
- Exponential Moving Averages (EMA)
- MACD (fast, slow, signal)

### Volatility and risk
- ATR (Average True Range)
- GARCH-based conditional volatility

### Breakout and range structure
- Rolling highs and lows (5, 20, 60 days)
- Bollinger Bands (upper, middle, lower)

### Pattern-based signals
- Selected candlestick patterns (e.g. hammer, doji)

All features are aligned in time and computed using only past information
to avoid look-ahead bias.

---

## 3. Target Construction

Two supervised learning targets are defined:

- Regression target:
  - 7-day forward return

- Classification target:
  - Direction of the 7-day forward return (up / down)

Targets are shifted forward in time and strictly excluded from feature
construction to preserve causality.

---

## 4. News Sentiment Integration

To demonstrate the integration of non-numerical information, the pipeline
includes daily news sentiment features.

- News headlines are collected from external sources
- Sentiment is computed using NLP-based polarity scoring
- Daily aggregates are created:
  - mean sentiment
  - sentiment standard deviation
  - headline count

Sentiment features are merged with market data by date and treated as
additional exogenous predictors.

---

## 5. Market Regime Detection

A simple trend regime indicator is introduced to model market state.

- Bullish regime: short-term trend above long-term trend
- Bearish regime: short-term trend below long-term trend

The regime feature is used both as:
- an input feature for ML models
- a filter for regime-aware trading strategies

---

## 6. Model Training

Multiple supervised learning models are trained:

### Baseline models
- Linear Regression (returns)
- Logistic Regression (direction)

### Advanced models
- Random Forest
- XGBoost (regression and classification)

Models are trained using time-based train/test splits
(last 20% of observations used as out-of-sample data).

Hyperparameters for XGBoost are optimized using Optuna.

---

## 7. Prediction vs Decision Separation

A key design principle of the pipeline is the separation between:

- prediction (machine learning models)
- decision-making (trading strategies)

Model outputs are not traded directly.
Instead, they are passed into rule-based ensemble strategies
that control exposure, confidence, and turnover.

---

## 8. Ensemble Trading Strategies

Several ensemble strategies are evaluated:

- **V1** – binary exposure based on strong prediction signals
- **V2** – continuous exposure scaled by model confidence
- **V3** – confidence-weighted exposure with minimum position thresholds
- **V4** – regime-aware strategy with trend-based filtering

Each strategy represents a different trade-off between aggressiveness,
turnover, and robustness.

---

## 9. Backtesting Framework

Strategies are evaluated using strict out-of-sample backtesting.

- No retraining on test data
- Positions derived only from past information
- Portfolio returns computed at 7-day frequency

For each strategy, the pipeline computes:
- equity curve
- total and annualized return
- volatility and Sharpe ratio
- maximum drawdown
- hit ratio
- number of active trades

Full per-period backtest data is saved for further analysis and visualization.

---

## 10. Transaction Cost Analysis

Transaction costs are explicitly modeled using turnover-based costs.

- Cost levels: 5 bps, 10 bps, 20 bps
- Costs applied to changes in position size
- Net returns evaluated alongside gross returns

This analysis highlights the sensitivity of each strategy to realistic
market frictions.

---

## 11. Visualization and Analysis

Equity curves are generated for:

- gross returns
- net returns under different cost assumptions

This allows direct comparison of strategy robustness and scalability.

---

## 12. Research Focus

The pipeline is designed to answer the following research questions:

- Do ensemble strategies outperform single-model predictions?
- How sensitive are ML-based strategies to transaction costs?
- Can non-price information (news sentiment) improve stability?
- Does regime awareness reduce downside risk?

The system is intentionally modular to allow further extensions,
such as alternative NLP models or dynamic regime detection.

---

## 13. Reproducibility & Execution

The entire pipeline can be executed end-to-end using the provided
pipeline scripts. Intermediate datasets, models, and backtest artifacts
are persisted to disk to ensure full reproducibility of results.

---