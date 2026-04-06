from __future__ import annotations

from dataclasses import asdict

import pandas as pd

from src.models import Position, Trade


class Portfolio:
    def __init__(self, starting_cash: float) -> None:
        self.starting_cash = starting_cash
        self.cash = starting_cash
        self.current_position: Position | None = None
        self.realized_pnl = 0.0
        self.unrealized_pnl = 0.0
        self.total_equity = starting_cash
        self.equity_history: list[dict[str, float | pd.Timestamp]] = []
        self.trade_log: list[Trade] = []

    def open_position(
        self,
        symbol: str,
        quantity: int,
        entry_date: pd.Timestamp,
        entry_price: float,
        commission: float,
        signal_date: pd.Timestamp,
        slippage_pct: float,
        reason: str,
    ) -> None:
        if quantity <= 0:
            raise ValueError("quantity must be positive")
        gross_value = quantity * entry_price
        total_cost = gross_value + commission
        if total_cost > self.cash:
            raise ValueError("Insufficient cash to open position")

        self.cash -= total_cost
        self.current_position = Position(
            symbol=symbol,
            quantity=quantity,
            entry_date=entry_date,
            entry_price=entry_price,
            current_price=entry_price,
            entry_commission=commission,
        )
        self.trade_log.append(
            Trade(
                symbol=symbol,
                side="BUY",
                quantity=quantity,
                signal_date=signal_date,
                execution_date=entry_date,
                execution_price=entry_price,
                gross_value=gross_value,
                commission=commission,
                slippage_pct=slippage_pct,
                reason=reason,
            )
        )

    def close_position(
        self,
        exit_date: pd.Timestamp,
        exit_price: float,
        commission: float,
        signal_date: pd.Timestamp,
        slippage_pct: float,
        reason: str,
    ) -> None:
        if self.current_position is None:
            raise ValueError("No open position to close")

        gross_value = self.current_position.quantity * exit_price
        proceeds = gross_value - commission
        realized_pnl = (
            (exit_price - self.current_position.entry_price) * self.current_position.quantity
            - self.current_position.entry_commission
            - commission
        )
        self.cash += proceeds
        self.realized_pnl += realized_pnl
        self.trade_log.append(
            Trade(
                symbol=self.current_position.symbol,
                side="SELL",
                quantity=self.current_position.quantity,
                signal_date=signal_date,
                execution_date=exit_date,
                execution_price=exit_price,
                gross_value=gross_value,
                commission=commission,
                slippage_pct=slippage_pct,
                reason=reason,
                realized_pnl=realized_pnl,
            )
        )
        self.current_position = None
        self.unrealized_pnl = 0.0

    def mark_to_market(self, current_price: float, timestamp: pd.Timestamp) -> None:
        if self.current_position is None:
            self.unrealized_pnl = 0.0
            self.total_equity = self.cash
        else:
            self.current_position.current_price = current_price
            self.unrealized_pnl = self.current_position.unrealized_pnl
            self.total_equity = self.cash + self.current_position.market_value

        self.equity_history.append(
            {
                "Date": timestamp,
                "Cash": self.cash,
                "TotalEquity": self.total_equity,
                "RealizedPnL": self.realized_pnl,
                "UnrealizedPnL": self.unrealized_pnl,
            }
        )

    def get_total_equity(self, current_price: float | None = None) -> float:
        if self.current_position is None:
            return self.cash
        if current_price is not None:
            self.current_position.current_price = current_price
        return self.cash + self.current_position.market_value

    def trade_history_frame(self) -> pd.DataFrame:
        if not self.trade_log:
            return pd.DataFrame(
                columns=[
                    "symbol",
                    "side",
                    "quantity",
                    "signal_date",
                    "execution_date",
                    "execution_price",
                    "gross_value",
                    "commission",
                    "slippage_pct",
                    "reason",
                    "realized_pnl",
                ]
            )
        return pd.DataFrame([asdict(trade) for trade in self.trade_log])
