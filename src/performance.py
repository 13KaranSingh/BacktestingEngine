from __future__ import annotations

import numpy as np
import pandas as pd


class PerformanceAnalyzer:
    def compute_metrics(
        self,
        equity_curve: pd.DataFrame,
        trades: pd.DataFrame,
        benchmark_curve: pd.DataFrame,
    ) -> tuple[dict[str, float], pd.Series]:
        if equity_curve.empty:
            raise ValueError("Equity curve is empty.")

        working = equity_curve.copy()
        working["Date"] = pd.to_datetime(working["Date"])
        working = working.sort_values("Date").reset_index(drop=True)
        working["Returns"] = working["TotalEquity"].pct_change().fillna(0.0)

        total_return = working["TotalEquity"].iloc[-1] / working["TotalEquity"].iloc[0] - 1
        num_days = max((working["Date"].iloc[-1] - working["Date"].iloc[0]).days, 1)
        annualized_return = (1 + total_return) ** (365 / num_days) - 1

        return_std = working["Returns"].std(ddof=0)
        sharpe_ratio = 0.0 if return_std == 0 else np.sqrt(252) * working["Returns"].mean() / return_std

        running_peak = working["TotalEquity"].cummax()
        drawdown_series = working["TotalEquity"] / running_peak - 1
        max_drawdown = drawdown_series.min()

        closed_trades = trades[trades["side"] == "SELL"].copy() if not trades.empty else pd.DataFrame()
        winners = closed_trades[closed_trades["realized_pnl"] > 0]
        losers = closed_trades[closed_trades["realized_pnl"] < 0]
        win_rate = 0.0 if closed_trades.empty else len(winners) / len(closed_trades)
        avg_gain = 0.0 if winners.empty else winners["realized_pnl"].mean()
        avg_loss = 0.0 if losers.empty else losers["realized_pnl"].mean()
        gross_profit = winners["realized_pnl"].sum() if not winners.empty else 0.0
        gross_loss = abs(losers["realized_pnl"].sum()) if not losers.empty else 0.0
        profit_factor = np.inf if gross_loss == 0 and gross_profit > 0 else (
            0.0 if gross_loss == 0 else gross_profit / gross_loss
        )

        benchmark_return = (
            benchmark_curve["BenchmarkEquity"].iloc[-1] / benchmark_curve["BenchmarkEquity"].iloc[0] - 1
        )
        alpha = total_return - benchmark_return

        metrics = {
            "total_return": total_return,
            "annualized_return": annualized_return,
            "sharpe_ratio": float(sharpe_ratio),
            "max_drawdown": float(max_drawdown),
            "win_rate": float(win_rate),
            "number_of_trades": float(len(closed_trades)),
            "average_gain_on_winners": float(avg_gain),
            "average_loss_on_losers": float(avg_loss),
            "profit_factor": float(profit_factor) if np.isfinite(profit_factor) else float("inf"),
            "benchmark_return": float(benchmark_return),
            "alpha_vs_benchmark": float(alpha),
        }
        drawdown_series.index = working["Date"]
        drawdown_series.name = "Drawdown"
        return metrics, drawdown_series

    def build_benchmark_curve(self, data: pd.DataFrame, starting_cash: float) -> pd.DataFrame:
        working = data[["Date", "Close"]].copy()
        initial_close = working["Close"].iloc[0]
        shares = starting_cash / initial_close
        working["BenchmarkEquity"] = shares * working["Close"]
        working["BenchmarkReturn"] = working["BenchmarkEquity"] / starting_cash - 1
        return working

    def build_trade_summary(self, trades: pd.DataFrame) -> pd.DataFrame:
        if trades.empty:
            return trades.copy()
        summary = trades.copy()
        summary["signal_date"] = pd.to_datetime(summary["signal_date"])
        summary["execution_date"] = pd.to_datetime(summary["execution_date"])
        return summary.sort_values("execution_date").reset_index(drop=True)
