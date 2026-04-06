from __future__ import annotations

import pandas as pd

from src.models import Action
from src.portfolio import Portfolio
from src.strategies import BreakoutStrategy, MeanReversionStrategy, MovingAverageCrossoverStrategy


def test_moving_average_crossover_buy_signal() -> None:
    strategy = MovingAverageCrossoverStrategy(short_window=2, long_window=3)
    history = pd.DataFrame(
        {
            "Date": pd.date_range("2024-01-01", periods=4, freq="D"),
            "Open": [10, 10, 10, 10],
            "High": [10, 11, 12, 13],
            "Low": [9, 9, 9, 9],
            "Close": [10, 9, 10, 13],
            "Volume": [100] * 4,
        }
    )

    signal = strategy.generate_signal(history, Portfolio(10_000), config=None)

    assert signal.action == Action.BUY


def test_mean_reversion_buy_signal() -> None:
    strategy = MeanReversionStrategy(lookback_window=3, threshold_pct=0.05)
    history = pd.DataFrame(
        {
            "Date": pd.date_range("2024-01-01", periods=3, freq="D"),
            "Open": [10, 10, 10],
            "High": [11, 11, 11],
            "Low": [9, 9, 8],
            "Close": [10, 10, 8],
            "Volume": [100] * 3,
        }
    )

    signal = strategy.generate_signal(history, Portfolio(10_000), config=None)

    assert signal.action == Action.BUY


def test_breakout_buy_signal() -> None:
    strategy = BreakoutStrategy(breakout_lookback=3, exit_lookback=2)
    history = pd.DataFrame(
        {
            "Date": pd.date_range("2024-01-01", periods=4, freq="D"),
            "Open": [10, 10, 10, 10],
            "High": [10, 11, 12, 13],
            "Low": [9, 9, 9, 10],
            "Close": [10, 10, 11, 13],
            "Volume": [100] * 4,
        }
    )

    signal = strategy.generate_signal(history, Portfolio(10_000), config=None)

    assert signal.action == Action.BUY
