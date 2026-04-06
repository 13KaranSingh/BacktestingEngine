from __future__ import annotations

from dataclasses import dataclass
from math import floor
import pandas as pd

from src.models import Action, BacktestConfig, BacktestResult, Signal, SizingMode
from src.performance import PerformanceAnalyzer
from src.portfolio import Portfolio


@dataclass(slots=True)
class PendingOrder:
    signal: Signal


class BacktestEngine:
    def __init__(self) -> None:
        self.analyzer = PerformanceAnalyzer()

    def run(
        self,
        data: pd.DataFrame,
        strategy,
        portfolio: Portfolio,
        config: BacktestConfig,
    ) -> BacktestResult:
        self.set_runtime_config(config)
        pending_order: PendingOrder | None = None
        working_data = data.reset_index(drop=True).copy()

        for i in range(len(working_data)):
            row = working_data.iloc[i]
            current_date = pd.Timestamp(row["Date"])

            if pending_order is not None:
                self._execute_pending_order(
                    pending_order=pending_order,
                    row=row,
                    portfolio=portfolio,
                    config=config,
                )
                pending_order = None

            portfolio.mark_to_market(row["Close"], current_date)

            if i == len(working_data) - 1:
                continue

            risk_signal = self._risk_management_signal(row, portfolio, current_date)
            if risk_signal is not None:
                pending_order = PendingOrder(risk_signal)
                continue

            history = working_data.iloc[: i + 1].copy()
            signal = strategy.generate_signal(history=history, portfolio=portfolio, config=config)
            if signal.action != Action.HOLD:
                pending_order = PendingOrder(signal)

        if portfolio.current_position is not None:
            final_row = working_data.iloc[-1]
            forced_signal = Signal(
                action=Action.SELL,
                timestamp=pd.Timestamp(final_row["Date"]),
                reason="Final bar liquidation.",
            )
            self._execute_exit_at_close(
                forced_signal=forced_signal,
                row=final_row,
                portfolio=portfolio,
                config=config,
            )
            portfolio.mark_to_market(final_row["Close"], pd.Timestamp(final_row["Date"]))

        equity_curve = pd.DataFrame(portfolio.equity_history)
        trade_history = portfolio.trade_history_frame()
        benchmark_curve = self.analyzer.build_benchmark_curve(working_data, config.starting_cash)
        metrics, drawdown_series = self.analyzer.compute_metrics(
            equity_curve=equity_curve,
            trades=trade_history,
            benchmark_curve=benchmark_curve,
        )

        return BacktestResult(
            equity_curve=equity_curve,
            trade_history=trade_history,
            metrics=metrics,
            drawdown_series=drawdown_series,
            benchmark_curve=benchmark_curve,
            strategy_name=strategy.name,
            strategy_params=getattr(strategy, "params", {}),
        )

    def _execute_pending_order(
        self,
        pending_order: PendingOrder,
        row: pd.Series,
        portfolio: Portfolio,
        config: BacktestConfig,
    ) -> None:
        signal = pending_order.signal
        execution_price = self._apply_slippage(row["Open"], signal.action, config.slippage_pct)
        commission_pct = config.commission_pct

        if signal.action == Action.BUY and portfolio.current_position is None:
            quantity = self._determine_quantity(
                cash=portfolio.cash,
                price=execution_price,
                allocation=signal.allocation or config.fixed_fraction,
                sizing_mode=config.sizing_mode,
                commission_pct=commission_pct,
            )
            if quantity <= 0:
                return
            gross_value = quantity * execution_price
            commission = gross_value * commission_pct
            if gross_value + commission > portfolio.cash:
                return
            portfolio.open_position(
                symbol=config.ticker,
                quantity=quantity,
                entry_date=pd.Timestamp(row["Date"]),
                entry_price=execution_price,
                commission=commission,
                signal_date=signal.timestamp,
                slippage_pct=config.slippage_pct,
                reason=signal.reason,
            )

        if signal.action == Action.SELL and portfolio.current_position is not None:
            gross_value = portfolio.current_position.quantity * execution_price
            commission = gross_value * commission_pct
            portfolio.close_position(
                exit_date=pd.Timestamp(row["Date"]),
                exit_price=execution_price,
                commission=commission,
                signal_date=signal.timestamp,
                slippage_pct=config.slippage_pct,
                reason=signal.reason,
            )

    def _execute_exit_at_close(
        self,
        forced_signal: Signal,
        row: pd.Series,
        portfolio: Portfolio,
        config: BacktestConfig,
    ) -> None:
        execution_price = self._apply_slippage(row["Close"], Action.SELL, config.slippage_pct)
        gross_value = portfolio.current_position.quantity * execution_price
        commission = gross_value * config.commission_pct
        portfolio.close_position(
            exit_date=pd.Timestamp(row["Date"]),
            exit_price=execution_price,
            commission=commission,
            signal_date=forced_signal.timestamp,
            slippage_pct=config.slippage_pct,
            reason=forced_signal.reason,
        )

    def _determine_quantity(
        self,
        cash: float,
        price: float,
        allocation: float,
        sizing_mode: SizingMode,
        commission_pct: float,
    ) -> int:
        target_fraction = 1.0 if sizing_mode == SizingMode.ALL_IN else allocation
        investable_cash = cash * min(max(target_fraction, 0.0), 1.0)
        denominator = price * (1 + commission_pct)
        return floor(investable_cash / denominator)

    def _apply_slippage(self, reference_price: float, action: Action, slippage_pct: float) -> float:
        if action == Action.BUY:
            return reference_price * (1 + slippage_pct)
        if action == Action.SELL:
            return reference_price * (1 - slippage_pct)
        return reference_price

    def _risk_management_signal(
        self,
        row: pd.Series,
        portfolio: Portfolio,
        timestamp: pd.Timestamp,
    ) -> Signal | None:
        if portfolio.current_position is None:
            return None

        entry_price = portfolio.current_position.entry_price
        low = row["Low"]
        high = row["High"]
        stop_loss_pct = None
        take_profit_pct = None

        # Portfolio stores only state; thresholds are owned by config at runtime.
        if hasattr(self, "_runtime_config"):
            stop_loss_pct = self._runtime_config.stop_loss_pct
            take_profit_pct = self._runtime_config.take_profit_pct

        if stop_loss_pct is not None and low <= entry_price * (1 - stop_loss_pct):
            return Signal(Action.SELL, timestamp, reason="Stop loss triggered on daily bar.")
        if take_profit_pct is not None and high >= entry_price * (1 + take_profit_pct):
            return Signal(Action.SELL, timestamp, reason="Take profit triggered on daily bar.")
        return None

    def set_runtime_config(self, config: BacktestConfig) -> None:
        self._runtime_config = config
