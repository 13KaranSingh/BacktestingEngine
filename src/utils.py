from __future__ import annotations

from pathlib import Path
from typing import Iterable


REQUIRED_OHLCV_COLUMNS = ["Date", "Open", "High", "Low", "Close", "Volume"]


def ensure_data_dir(path: str | Path) -> Path:
    data_dir = Path(path)
    data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir


def cache_path_for_ticker(
    ticker: str,
    start_date: str,
    end_date: str,
    data_dir: str | Path = "data",
) -> Path:
    safe_ticker = ticker.upper().replace("/", "_")
    return ensure_data_dir(data_dir) / f"{safe_ticker}_{start_date}_{end_date}.csv"


def missing_columns(columns: Iterable[str]) -> list[str]:
    present = set(columns)
    return [column for column in REQUIRED_OHLCV_COLUMNS if column not in present]
