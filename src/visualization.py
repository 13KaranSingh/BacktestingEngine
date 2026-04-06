from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go


def build_price_chart(data: pd.DataFrame, trades: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=data["Date"], y=data["Close"], mode="lines", name="Close"))

    if not trades.empty:
        buys = trades[trades["side"] == "BUY"]
        sells = trades[trades["side"] == "SELL"]
        if not buys.empty:
            fig.add_trace(
                go.Scatter(
                    x=buys["execution_date"],
                    y=buys["execution_price"],
                    mode="markers",
                    name="Buy",
                    marker=dict(symbol="triangle-up", size=10),
                )
            )
        if not sells.empty:
            fig.add_trace(
                go.Scatter(
                    x=sells["execution_date"],
                    y=sells["execution_price"],
                    mode="markers",
                    name="Sell",
                    marker=dict(symbol="triangle-down", size=10),
                )
            )

    fig.update_layout(title="Price Chart with Trade Markers", xaxis_title="Date", yaxis_title="Price")
    return fig


def build_equity_curve_chart(equity_curve: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=equity_curve["Date"], y=equity_curve["TotalEquity"], mode="lines", name="Equity"))
    fig.update_layout(title="Equity Curve", xaxis_title="Date", yaxis_title="Portfolio Value")
    return fig


def build_drawdown_chart(drawdown_series: pd.Series) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=drawdown_series.index, y=drawdown_series.values, fill="tozeroy", name="Drawdown"))
    fig.update_layout(title="Drawdown", xaxis_title="Date", yaxis_title="Drawdown")
    return fig


def build_benchmark_comparison_chart(
    equity_curve: pd.DataFrame,
    benchmark_curve: pd.DataFrame,
) -> go.Figure:
    strategy_curve = equity_curve[["Date", "TotalEquity"]].copy()
    strategy_curve["StrategyReturn"] = strategy_curve["TotalEquity"] / strategy_curve["TotalEquity"].iloc[0] - 1

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=strategy_curve["Date"], y=strategy_curve["StrategyReturn"], mode="lines", name="Strategy")
    )
    fig.add_trace(
        go.Scatter(
            x=benchmark_curve["Date"],
            y=benchmark_curve["BenchmarkReturn"],
            mode="lines",
            name="Buy and Hold",
        )
    )
    fig.update_layout(title="Strategy vs Buy and Hold", xaxis_title="Date", yaxis_title="Cumulative Return")
    return fig
