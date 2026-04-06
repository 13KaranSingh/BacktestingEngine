from __future__ import annotations

import pandas as pd

from src.models import Action, Signal
from src.strategy_base import Strategy


class MovingAverageCrossoverStrategy(Strategy):
    name = "Moving Average Crossover"

    def __init__(self, short_window: int = 20, long_window: int = 50) -> None:
        if short_window >= long_window:
            raise ValueError("short_window must be less than long_window")
        super().__init__(short_window=short_window, long_window=long_window)
        self.short_window = short_window
        self.long_window = long_window

    def generate_signal(self, history: pd.DataFrame, portfolio, config) -> Signal:
        closes = history["Close"]
        timestamp = history.iloc[-1]["Date"]
        if len(history) < self.long_window + 1:
            return Signal(Action.HOLD, timestamp, reason="Insufficient history for moving averages.")

        short_ma = closes.rolling(self.short_window).mean()
        long_ma = closes.rolling(self.long_window).mean()
        prev_short, curr_short = short_ma.iloc[-2], short_ma.iloc[-1]
        prev_long, curr_long = long_ma.iloc[-2], long_ma.iloc[-1]

        if prev_short <= prev_long and curr_short > curr_long and portfolio.current_position is None:
            return Signal(Action.BUY, timestamp, allocation=1.0, reason="Bullish moving average crossover.")
        if prev_short >= prev_long and curr_short < curr_long and portfolio.current_position is not None:
            return Signal(Action.SELL, timestamp, reason="Bearish moving average crossover.")
        return Signal(Action.HOLD, timestamp, reason="No moving average crossover.")


class MeanReversionStrategy(Strategy):
    name = "Mean Reversion"

    def __init__(self, lookback_window: int = 20, threshold_pct: float = 0.03) -> None:
        super().__init__(lookback_window=lookback_window, threshold_pct=threshold_pct)
        self.lookback_window = lookback_window
        self.threshold_pct = threshold_pct

    def generate_signal(self, history: pd.DataFrame, portfolio, config) -> Signal:
        timestamp = history.iloc[-1]["Date"]
        if len(history) < self.lookback_window:
            return Signal(Action.HOLD, timestamp, reason="Insufficient history for mean reversion.")

        rolling_mean = history["Close"].rolling(self.lookback_window).mean().iloc[-1]
        close = history.iloc[-1]["Close"]
        distance_pct = (close - rolling_mean) / rolling_mean

        if distance_pct <= -self.threshold_pct and portfolio.current_position is None:
            return Signal(Action.BUY, timestamp, allocation=1.0, reason="Price below rolling mean threshold.")
        if distance_pct >= 0 and portfolio.current_position is not None:
            return Signal(Action.SELL, timestamp, reason="Price reverted to rolling mean.")
        return Signal(Action.HOLD, timestamp, reason="No mean reversion signal.")


class BreakoutStrategy(Strategy):
    name = "Breakout"

    def __init__(self, breakout_lookback: int = 20, exit_lookback: int = 10) -> None:
        if exit_lookback >= breakout_lookback:
            raise ValueError("exit_lookback should generally be less than breakout_lookback")
        super().__init__(breakout_lookback=breakout_lookback, exit_lookback=exit_lookback)
        self.breakout_lookback = breakout_lookback
        self.exit_lookback = exit_lookback

    def generate_signal(self, history: pd.DataFrame, portfolio, config) -> Signal:
        timestamp = history.iloc[-1]["Date"]
        close = history.iloc[-1]["Close"]
        if len(history) < self.breakout_lookback + 1:
            return Signal(Action.HOLD, timestamp, reason="Insufficient history for breakout.")

        prior_high = history["High"].shift(1).rolling(self.breakout_lookback).max().iloc[-1]
        prior_low = history["Low"].shift(1).rolling(self.exit_lookback).min().iloc[-1]

        if close > prior_high and portfolio.current_position is None:
            return Signal(Action.BUY, timestamp, allocation=1.0, reason="Close above prior breakout high.")
        if close < prior_low and portfolio.current_position is not None:
            return Signal(Action.SELL, timestamp, reason="Close below exit lookback low.")
        return Signal(Action.HOLD, timestamp, reason="No breakout signal.")
