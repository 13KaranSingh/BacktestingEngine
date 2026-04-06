from __future__ import annotations

import pandas as pd

from src.portfolio import Portfolio


def test_portfolio_open_and_close_position_updates_cash_and_pnl() -> None:
    portfolio = Portfolio(starting_cash=1_000)
    portfolio.open_position(
        symbol="TEST",
        quantity=10,
        entry_date=pd.Timestamp("2024-01-02"),
        entry_price=50,
        commission=1,
        signal_date=pd.Timestamp("2024-01-01"),
        slippage_pct=0.001,
        reason="entry",
    )

    assert portfolio.cash == 499

    portfolio.close_position(
        exit_date=pd.Timestamp("2024-01-03"),
        exit_price=55,
        commission=1,
        signal_date=pd.Timestamp("2024-01-02"),
        slippage_pct=0.001,
        reason="exit",
    )

    assert portfolio.current_position is None
    assert portfolio.cash == 1_048
    assert portfolio.realized_pnl == 48
