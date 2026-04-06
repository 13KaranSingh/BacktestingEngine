from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from src.models import Signal


@dataclass(slots=True)
class StrategyConfig:
    params: dict[str, Any] = field(default_factory=dict)


class Strategy(ABC):
    name: str = "Base Strategy"

    def __init__(self, **params: Any) -> None:
        self.params = params

    @abstractmethod
    def generate_signal(
        self,
        history: pd.DataFrame,
        portfolio: Any,
        config: Any,
    ) -> Signal:
        raise NotImplementedError
