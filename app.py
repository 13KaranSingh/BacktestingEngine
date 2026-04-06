from __future__ import annotations

from io import BytesIO

import pandas as pd
import streamlit as st

from src.backtest_engine import BacktestEngine
from src.data_loader import DataLoader, DataValidationError
from src.models import BacktestConfig, SizingMode
from src.performance import PerformanceAnalyzer
from src.portfolio import Portfolio
from src.strategies import (
    BreakoutStrategy,
    MeanReversionStrategy,
    MovingAverageCrossoverStrategy,
)
from src.visualization import (
    build_benchmark_comparison_chart,
    build_drawdown_chart,
    build_equity_curve_chart,
    build_price_chart,
)


st.set_page_config(page_title="Systematic Trading Backtester", layout="wide")


def clear_results() -> None:
    st.session_state.backtest_result = None
    st.session_state.parameter_sweep = None
    st.session_state.parameter_sweep_strategy = None


def build_strategy(strategy_name: str, params: dict[str, float | int]):
    if strategy_name == "Moving Average Crossover":
        return MovingAverageCrossoverStrategy(
            short_window=int(params["short_window"]),
            long_window=int(params["long_window"]),
        )
    if strategy_name == "Mean Reversion":
        return MeanReversionStrategy(
            lookback_window=int(params["lookback_window"]),
            threshold_pct=float(params["threshold_pct"]),
        )
    return BreakoutStrategy(
        breakout_lookback=int(params["breakout_lookback"]),
        exit_lookback=int(params["exit_lookback"]),
    )


def required_lookback(strategy_name: str, params: dict[str, float | int]) -> int:
    if strategy_name == "Moving Average Crossover":
        return int(params["long_window"]) + 1
    if strategy_name == "Mean Reversion":
        return int(params["lookback_window"])
    return int(params["breakout_lookback"]) + 1


def run_backtest(
    data: pd.DataFrame,
    ticker: str,
    strategy_name: str,
    strategy_params: dict[str, float | int],
    starting_cash: float,
    commission_pct: float,
    slippage_pct: float,
    stop_loss_pct: float | None,
    take_profit_pct: float | None,
    sizing_mode: str,
    fixed_fraction: float,
):
    strategy = build_strategy(strategy_name, strategy_params)
    config = BacktestConfig(
        ticker=ticker.upper(),
        starting_cash=starting_cash,
        commission_pct=commission_pct / 100,
        slippage_pct=slippage_pct / 100,
        sizing_mode=SizingMode(sizing_mode),
        fixed_fraction=fixed_fraction,
        stop_loss_pct=stop_loss_pct / 100 if stop_loss_pct else None,
        take_profit_pct=take_profit_pct / 100 if take_profit_pct else None,
    )
    portfolio = Portfolio(starting_cash=starting_cash)
    engine = BacktestEngine()
    return engine.run(data=data, strategy=strategy, portfolio=portfolio, config=config)


def parameter_grid_for_strategy(strategy_name: str) -> list[dict[str, float | int]]:
    if strategy_name == "Moving Average Crossover":
        return [
            {"short_window": short_window, "long_window": long_window}
            for short_window in [5, 10, 20]
            for long_window in [50, 100, 200]
            if short_window < long_window
        ]
    if strategy_name == "Mean Reversion":
        return [
            {"lookback_window": lookback_window, "threshold_pct": threshold_pct}
            for lookback_window in [10, 20, 30]
            for threshold_pct in [0.02, 0.03, 0.05]
        ]
    return [
        {"breakout_lookback": breakout_lookback, "exit_lookback": exit_lookback}
        for breakout_lookback in [20, 50, 100]
        for exit_lookback in [5, 10, 20]
        if exit_lookback < breakout_lookback
    ]


def run_parameter_sweep(
    data: pd.DataFrame,
    ticker: str,
    strategy_name: str,
    starting_cash: float,
    commission_pct: float,
    slippage_pct: float,
) -> pd.DataFrame:
    results: list[dict[str, float | int]] = []
    parameter_grid = parameter_grid_for_strategy(strategy_name)

    for strategy_params in parameter_grid:
        if len(data) <= required_lookback(strategy_name, strategy_params):
            continue
        result = run_backtest(
            data=data,
            ticker=ticker,
            strategy_name=strategy_name,
            strategy_params=strategy_params,
            starting_cash=starting_cash,
            commission_pct=commission_pct,
            slippage_pct=slippage_pct,
            stop_loss_pct=None,
            take_profit_pct=None,
            sizing_mode=SizingMode.ALL_IN.value,
            fixed_fraction=1.0,
        )
        row: dict[str, float | int] = dict(strategy_params)
        row.update(
            {
                "sharpe_ratio": result.metrics["sharpe_ratio"],
                "total_return": result.metrics["total_return"],
                "max_drawdown": result.metrics["max_drawdown"],
            }
        )
        results.append(row)

    if not results:
        return pd.DataFrame()
    return pd.DataFrame(results).sort_values(
        by=["sharpe_ratio", "total_return", "max_drawdown"],
        ascending=[False, False, False],
    )


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    buffer = BytesIO()
    df.to_csv(buffer, index=False)
    return buffer.getvalue()


def render_instruction_block() -> None:
    st.title("Python Backtesting Engine for Systematic Trading Research")
    st.markdown(
        """
        This app evaluates systematic trading hypotheses on historical daily OHLCV data with explicit assumptions around
        execution, slippage, fees, and portfolio accounting.

        How to use:
        1. Load data for a ticker and date range.
        2. Choose a strategy and research assumptions.
        3. Run the backtest and compare results against buy-and-hold.

        Strategy definitions:
        - Moving Average Crossover: buys on a bullish short/long moving-average cross and exits on a bearish cross.
        - Mean Reversion: buys when price is sufficiently below a rolling mean and exits after reversion.
        - Breakout: buys on a close above a prior high and exits on a break below a trailing range low.

        Assumptions and limitations:
        - Daily bars only.
        - Strategy signals are generated using information through day t and execute at the next day open.
        - Yahoo Finance via `yfinance` is the V1 data source.
        - Long-only, single-asset, no leverage.
        - Stop loss and take profit are checked against daily bar ranges and schedule an exit for the next session open.
        - Research and educational use only.
        """
    )


def render_metrics(metrics: dict[str, float]) -> None:
    cards = st.columns(5)
    cards[0].metric("Total Return", f"{metrics['total_return']:.2%}")
    cards[1].metric("Annualized Return", f"{metrics['annualized_return']:.2%}")
    cards[2].metric("Sharpe", f"{metrics['sharpe_ratio']:.2f}")
    cards[3].metric("Max Drawdown", f"{metrics['max_drawdown']:.2%}")
    cards[4].metric("Win Rate", f"{metrics['win_rate']:.2%}")

    more_cards = st.columns(5)
    more_cards[0].metric("Trades", f"{int(metrics['number_of_trades'])}")
    more_cards[1].metric("Avg Winner", f"{metrics['average_gain_on_winners']:.2f}")
    more_cards[2].metric("Avg Loser", f"{metrics['average_loss_on_losers']:.2f}")
    more_cards[3].metric("Profit Factor", f"{metrics['profit_factor']:.2f}")
    more_cards[4].metric("Alpha vs Benchmark", f"{metrics['alpha_vs_benchmark']:.2%}")


def main() -> None:
    render_instruction_block()

    if "loaded_data" not in st.session_state:
        st.session_state.loaded_data = None
    if "backtest_result" not in st.session_state:
        st.session_state.backtest_result = None
    if "parameter_sweep" not in st.session_state:
        st.session_state.parameter_sweep = None
    if "parameter_sweep_strategy" not in st.session_state:
        st.session_state.parameter_sweep_strategy = None

    loader = DataLoader()
    analyzer = PerformanceAnalyzer()

    with st.sidebar:
        st.header("Inputs")
        ticker = st.text_input("Ticker", value="SPY").upper()
        start_date = st.date_input("Start Date", value=pd.Timestamp("2018-01-01"))
        end_date = st.date_input("End Date", value=pd.Timestamp("2024-12-31"))
        starting_cash = st.number_input("Starting Capital", min_value=1_000.0, value=100_000.0, step=1_000.0)
        strategy_name = st.selectbox(
            "Strategy",
            ["Moving Average Crossover", "Mean Reversion", "Breakout"],
        )

        strategy_params: dict[str, float | int] = {}
        if strategy_name == "Moving Average Crossover":
            strategy_params["short_window"] = st.number_input("Short Window", min_value=2, value=20)
            strategy_params["long_window"] = st.number_input("Long Window", min_value=5, value=50)
        elif strategy_name == "Mean Reversion":
            strategy_params["lookback_window"] = st.number_input("Lookback Window", min_value=2, value=20)
            strategy_params["threshold_pct"] = st.number_input("Threshold %", min_value=0.1, value=3.0, step=0.1)
            strategy_params["threshold_pct"] = float(strategy_params["threshold_pct"]) / 100
        else:
            strategy_params["breakout_lookback"] = st.number_input("Breakout Lookback", min_value=5, value=20)
            strategy_params["exit_lookback"] = st.number_input("Exit Lookback", min_value=2, value=10)

        commission_pct = st.number_input("Commission %", min_value=0.0, value=0.10, step=0.01)
        slippage_pct = st.number_input("Slippage %", min_value=0.0, value=0.05, step=0.01)
        stop_loss_pct = st.number_input("Stop Loss %", min_value=0.0, value=0.0, step=0.1)
        take_profit_pct = st.number_input("Take Profit %", min_value=0.0, value=0.0, step=0.1)
        sizing_mode = st.selectbox("Sizing Mode", [SizingMode.ALL_IN.value, SizingMode.FIXED_FRACTION.value])
        fixed_fraction = st.slider("Fixed Fraction", min_value=0.1, max_value=1.0, value=1.0, step=0.1)
        benchmark_toggle = st.checkbox("Show Benchmark Comparison", value=True)
        refresh_data = st.checkbox("Refresh Data", value=False)

        load_data = st.button("Load Data", width="stretch")
        run_bt = st.button("Run Backtest", width="stretch")
        run_sweep = st.button("Run Parameter Sweep", width="stretch")
        reset = st.button("Reset", width="stretch")

    if reset:
        for key in ["loaded_data", "backtest_result", "parameter_sweep"]:
            st.session_state.pop(key, None)
        st.rerun()

    if load_data:
        clear_results()
        if start_date >= end_date:
            st.session_state.loaded_data = None
            st.error("Start date must be earlier than end date.")
        else:
            try:
                loaded_data, cache_path = loader.get_data(
                    ticker=ticker,
                    start_date=str(start_date),
                    end_date=str(end_date),
                    refresh=refresh_data,
                )
                loader.validate_indicator_lookback(loaded_data, required_lookback(strategy_name, strategy_params))
                st.session_state.loaded_data = loaded_data
                st.success(f"Loaded {len(loaded_data)} rows from {cache_path}.")
            except (DataValidationError, ValueError, FileNotFoundError) as exc:
                st.session_state.loaded_data = None
                st.error(str(exc))

    if run_bt:
        if st.session_state.loaded_data is None:
            st.error("Load data before running a backtest.")
        else:
            try:
                loader.validate_indicator_lookback(
                    st.session_state.loaded_data,
                    required_lookback(strategy_name, strategy_params),
                )
                st.session_state.backtest_result = run_backtest(
                    data=st.session_state.loaded_data,
                    ticker=ticker,
                    strategy_name=strategy_name,
                    strategy_params=strategy_params,
                    starting_cash=starting_cash,
                    commission_pct=commission_pct,
                    slippage_pct=slippage_pct,
                    stop_loss_pct=stop_loss_pct,
                    take_profit_pct=take_profit_pct,
                    sizing_mode=sizing_mode,
                    fixed_fraction=fixed_fraction,
                )
            except Exception as exc:  # noqa: BLE001
                st.session_state.backtest_result = None
                st.error(f"Backtest failed: {exc}")

    if run_sweep:
        if st.session_state.loaded_data is None:
            st.error("Load data before running the parameter sweep.")
        else:
            try:
                st.session_state.parameter_sweep = run_parameter_sweep(
                    data=st.session_state.loaded_data,
                    ticker=ticker,
                    strategy_name=strategy_name,
                    starting_cash=starting_cash,
                    commission_pct=commission_pct,
                    slippage_pct=slippage_pct,
                )
                st.session_state.parameter_sweep_strategy = strategy_name
            except Exception as exc:  # noqa: BLE001
                st.session_state.parameter_sweep = None
                st.session_state.parameter_sweep_strategy = None
                st.error(f"Parameter sweep failed: {exc}")

    if st.session_state.loaded_data is not None:
        st.subheader("Loaded Data")
        st.dataframe(st.session_state.loaded_data.tail(10), width="stretch")

    result = st.session_state.backtest_result
    if result is not None and st.session_state.loaded_data is not None:
        st.subheader("Strategy Summary")
        st.write(f"Strategy: `{result.strategy_name}`")
        st.json(result.strategy_params)

        st.subheader("Parameter Summary")
        config_summary = {
            "ticker": ticker,
            "start_date": str(start_date),
            "end_date": str(end_date),
            "starting_cash": starting_cash,
            "commission_pct": commission_pct,
            "slippage_pct": slippage_pct,
            "stop_loss_pct": stop_loss_pct,
            "take_profit_pct": take_profit_pct,
            "sizing_mode": sizing_mode,
            "fixed_fraction": fixed_fraction,
        }
        st.json(config_summary)

        st.subheader("Performance Metrics")
        render_metrics(result.metrics)

        st.plotly_chart(
            build_price_chart(st.session_state.loaded_data, result.trade_history),
            width="stretch",
        )
        st.plotly_chart(build_equity_curve_chart(result.equity_curve), width="stretch")
        st.plotly_chart(build_drawdown_chart(result.drawdown_series), width="stretch")

        if benchmark_toggle:
            st.plotly_chart(
                build_benchmark_comparison_chart(result.equity_curve, result.benchmark_curve),
                width="stretch",
            )

        st.subheader("Trade History")
        trade_summary = analyzer.build_trade_summary(result.trade_history)
        st.dataframe(trade_summary, width="stretch")
        st.download_button(
            "Download Trades CSV",
            data=to_csv_bytes(trade_summary),
            file_name=f"{ticker.lower()}_trades.csv",
            mime="text/csv",
        )
        st.download_button(
            "Download Equity Curve CSV",
            data=to_csv_bytes(result.equity_curve),
            file_name=f"{ticker.lower()}_equity_curve.csv",
            mime="text/csv",
        )

    if st.session_state.parameter_sweep is not None:
        sweep_strategy_name = st.session_state.parameter_sweep_strategy or strategy_name
        st.subheader(f"{sweep_strategy_name} Parameter Sweep")
        st.dataframe(st.session_state.parameter_sweep, width="stretch")


if __name__ == "__main__":
    main()
