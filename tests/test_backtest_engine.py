from __future__ import annotations

import pandas as pd

from src.backtest_engine import BacktestEngine
from src.models import BacktestConfig
from src.portfolio import Portfolio
from src.strategies import MovingAverageCrossoverStrategy


def test_backtest_engine_runs_and_generates_results() -> None:
    data = pd.DataFrame(
        {
            "Date": pd.date_range("2024-01-01", periods=8, freq="D"),
            "Open": [10, 10, 10, 11, 12, 13, 14, 15],
            "High": [10, 10, 11, 12, 13, 14, 15, 16],
            "Low": [9, 9, 9, 10, 11, 12, 13, 14],
            "Close": [10, 9, 10, 12, 13, 14, 13, 12],
            "Volume": [100] * 8,
        }
    )
    engine = BacktestEngine()
    strategy = MovingAverageCrossoverStrategy(short_window=2, long_window=3)
    portfolio = Portfolio(starting_cash=10_000)
    config = BacktestConfig(ticker="TEST", commission_pct=0.0, slippage_pct=0.0, starting_cash=10_000)

    result = engine.run(data=data, strategy=strategy, portfolio=portfolio, config=config)

    assert not result.equity_curve.empty
    assert "total_return" in result.metrics
    assert isinstance(result.trade_history, pd.DataFrame)
