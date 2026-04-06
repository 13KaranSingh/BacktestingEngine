from __future__ import annotations

import pandas as pd
import pytest

from src.data_loader import DataLoader, DataValidationError


def test_validate_data_sorts_and_deduplicates() -> None:
    loader = DataLoader(data_dir="data")
    df = pd.DataFrame(
        {
            "Date": ["2024-01-03", "2024-01-01", "2024-01-01", "2024-01-02"],
            "Open": [3, 1, 1, 2],
            "High": [3, 1, 1, 2],
            "Low": [3, 1, 1, 2],
            "Close": [3, 1, 1, 2],
            "Volume": [300, 100, 100, 200],
        }
    )

    validated = loader.validate_data(df)

    assert list(validated["Date"].dt.strftime("%Y-%m-%d")) == ["2024-01-01", "2024-01-02", "2024-01-03"]


def test_validate_data_rejects_null_prices() -> None:
    loader = DataLoader(data_dir="data")
    df = pd.DataFrame(
        {
            "Date": ["2024-01-01", "2024-01-02"],
            "Open": [1, None],
            "High": [1, 2],
            "Low": [1, 2],
            "Close": [1, 2],
            "Volume": [100, 200],
        }
    )

    with pytest.raises(DataValidationError):
        loader.validate_data(df)
