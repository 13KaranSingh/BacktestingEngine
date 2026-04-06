from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import pandas as pd


class Action(str, Enum):
    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"


class SizingMode(str, Enum):
    ALL_IN = "all_in"
    FIXED_FRACTION = "fixed_fraction"


@dataclass(slots=True)
class Signal:
    action: Action
    timestamp: pd.Timestamp
    allocation: float | None = None
    quantity: int | None = None
    reason: str = ""


@dataclass(slots=True)
class Position:
    symbol: str
    quantity: int
    entry_date: pd.Timestamp
    entry_price: float
    current_price: float
    entry_commission: float = 0.0
    side: str = "LONG"

    @property
    def market_value(self) -> float:
        return self.quantity * self.current_price

    @property
    def unrealized_pnl(self) -> float:
        return (self.current_price - self.entry_price) * self.quantity


@dataclass(slots=True)
class Trade:
    symbol: str
    side: str
    quantity: int
    signal_date: pd.Timestamp
    execution_date: pd.Timestamp
    execution_price: float
    gross_value: float
    commission: float
    slippage_pct: float
    reason: str = ""
    realized_pnl: float = 0.0


@dataclass(slots=True)
class BacktestConfig:
    ticker: str
    starting_cash: float = 100_000.0
    commission_pct: float = 0.001
    slippage_pct: float = 0.0005
    sizing_mode: SizingMode = SizingMode.ALL_IN
    fixed_fraction: float = 1.0
    stop_loss_pct: float | None = None
    take_profit_pct: float | None = None


@dataclass(slots=True)
class BacktestResult:
    equity_curve: pd.DataFrame
    trade_history: pd.DataFrame
    metrics: dict[str, Any]
    drawdown_series: pd.Series
    benchmark_curve: pd.DataFrame
    strategy_name: str
    strategy_params: dict[str, Any] = field(default_factory=dict)
