# Python Backtesting Engine for Systematic Trading Research

## Project Overview

This project is a Python-based backtesting engine with a Streamlit research interface for evaluating systematic trading strategies on historical daily market data. It is designed as a lightweight quant research platform with explicit assumptions around order execution, transaction costs, portfolio accounting, and benchmark comparison.

Resume framing:

> Built a Python-based backtesting engine with a Streamlit research interface to evaluate systematic trading strategies on historical market data, implementing realistic execution assumptions, transaction-cost modeling, portfolio accounting, benchmark comparison, and parameter sensitivity analysis.

## Features

- Historical daily OHLCV data ingestion through `yfinance`
- Local CSV caching for reproducibility and faster repeated runs
- Three built-in strategies:
  - Moving Average Crossover
  - Mean Reversion
  - Breakout
- Next-day-open trade execution
- Commission and slippage modeling
- Portfolio accounting with cash, realized PnL, unrealized PnL, and equity tracking
- Benchmark comparison against buy-and-hold
- Risk metrics including Sharpe ratio and max drawdown
- Parameter sweep for moving-average crossover research
- Streamlit charts, trade logs, and CSV exports

## Architecture Diagram

```text
app.py
  -> DataLoader
  -> Strategy Factory
  -> BacktestEngine
       -> Strategy.generate_signal(history, portfolio, config)
       -> Portfolio.open_position / close_position / mark_to_market
       -> PerformanceAnalyzer
  -> visualization.py
```

## Project Structure

```text
project/
├── app.py
├── requirements.txt
├── README.md
├── data/
├── src/
│   ├── data_loader.py
│   ├── models.py
│   ├── strategy_base.py
│   ├── strategies.py
│   ├── portfolio.py
│   ├── backtest_engine.py
│   ├── performance.py
│   ├── visualization.py
│   └── utils.py
└── tests/
```

## Setup Instructions

1. Create and activate a Python 3.11+ virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

## How to Run

Start the Streamlit app:

```bash
streamlit run app.py
```

Run the test suite:

```bash
pytest
```

## Strategy Descriptions

### Moving Average Crossover

Buys when the short moving average crosses above the long moving average. Exits when the short moving average crosses below the long moving average.

### Mean Reversion

Buys when the close is sufficiently below a rolling average. Exits when price reverts back toward or above the rolling mean.

### Breakout

Buys when the close breaks above the prior N-day high. Exits when price falls below the trailing M-day low.

## Assumptions and Limitations

- Daily bars only
- Signals use information available through day `t`
- Strategy orders execute at the next day open
- Yahoo Finance data via `yfinance`
- Long-only, single-asset V1
- No leverage or shorting
- Stop-loss and take-profit are evaluated using daily bar ranges and exit on the next session open
- Intended for research and educational use only

## Screenshots

Placeholder for Streamlit UI screenshots.

## Future Improvements

- Dark theme UI polish
- Strategy comparison across multiple strategies at once
- Heatmap visualization for parameter sweep output
- Additional data sources
- Multi-asset support
