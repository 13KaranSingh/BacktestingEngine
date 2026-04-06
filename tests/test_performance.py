from __future__ import annotations

import pandas as pd
import pytest

from src.performance import PerformanceAnalyzer


def test_compute_metrics_returns_expected_fields() -> None:
    analyzer = PerformanceAnalyzer()
    equity_curve = pd.DataFrame(
        {
            "Date": pd.date_range("2024-01-01", periods=3, freq="D"),
            "TotalEquity": [100_000, 101_000, 102_000],
        }
    )
    trades = pd.DataFrame(
        {
            "side": ["BUY", "SELL"],
            "realized_pnl": [0.0, 1_000.0],
            "signal_date": pd.date_range("2024-01-01", periods=2, freq="D"),
            "execution_date": pd.date_range("2024-01-01", periods=2, freq="D"),
        }
    )
    benchmark_curve = pd.DataFrame(
        {
            "Date": pd.date_range("2024-01-01", periods=3, freq="D"),
            "BenchmarkEquity": [100_000, 100_500, 101_000],
            "BenchmarkReturn": [0.0, 0.005, 0.01],
        }
    )

    metrics, drawdown = analyzer.compute_metrics(equity_curve, trades, benchmark_curve)

    assert metrics["total_return"] > 0
    assert metrics["benchmark_return"] == pytest.approx(0.01)
    assert len(drawdown) == 3
