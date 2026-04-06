from __future__ import annotations

from pathlib import Path

import pandas as pd
import yfinance as yf

from src.utils import REQUIRED_OHLCV_COLUMNS, cache_path_for_ticker, missing_columns


class DataValidationError(ValueError):
    """Raised when market data fails validation."""


class DataLoader:
    def __init__(self, data_dir: str | Path = "data") -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def fetch_data(self, ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
        df = yf.download(
            tickers=ticker,
            start=start_date,
            end=end_date,
            interval="1d",
            progress=False,
            auto_adjust=False,
        )
        if df.empty:
            raise DataValidationError(f"No data returned for {ticker} between {start_date} and {end_date}.")

        df = df.reset_index()
        return self.validate_data(df)

    def load_cached_data(self, path: str | Path) -> pd.DataFrame:
        csv_path = Path(path)
        if not csv_path.exists():
            raise FileNotFoundError(f"Cached data not found: {csv_path}")
        df = pd.read_csv(csv_path, parse_dates=["Date"])
        return self.validate_data(df)

    def save_data(self, df: pd.DataFrame, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)

    def get_data(
        self,
        ticker: str,
        start_date: str,
        end_date: str,
        refresh: bool = False,
    ) -> tuple[pd.DataFrame, Path]:
        path = cache_path_for_ticker(ticker, start_date, end_date, self.data_dir)
        if path.exists() and not refresh:
            return self.load_cached_data(path), path

        df = self.fetch_data(ticker, start_date, end_date)
        self.save_data(df, path)
        return df, path

    def validate_data(self, df: pd.DataFrame, min_length: int = 2) -> pd.DataFrame:
        working = df.copy()
        if isinstance(working.columns, pd.MultiIndex):
            working.columns = [col[0] if isinstance(col, tuple) else col for col in working.columns]

        missing = missing_columns(working.columns)
        if missing:
            raise DataValidationError(f"Missing required columns: {missing}")

        working = working[REQUIRED_OHLCV_COLUMNS].copy()
        working["Date"] = pd.to_datetime(working["Date"], errors="coerce")
        working = working.drop_duplicates(subset="Date").sort_values("Date").reset_index(drop=True)
        if working["Date"].isnull().any():
            raise DataValidationError("Null timestamps detected in Date column.")

        for column in ["Open", "High", "Low", "Close", "Volume"]:
            working[column] = pd.to_numeric(working[column], errors="coerce")

        if working[["Open", "High", "Low", "Close"]].isnull().any().any():
            raise DataValidationError("Nulls detected in required price columns.")

        if len(working) < min_length:
            raise DataValidationError(
                f"Dataset length {len(working)} is too short for the requested backtest."
            )

        return working

    def validate_indicator_lookback(self, df: pd.DataFrame, required_lookback: int) -> None:
        if len(df) <= required_lookback:
            raise DataValidationError(
                f"Dataset length {len(df)} is too short for lookback {required_lookback}."
            )
