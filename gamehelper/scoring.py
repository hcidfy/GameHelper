from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

from .types import FitOptions


@dataclass(frozen=True)
class DefaultScorer:
    id: str = "default"

    def score(self, cv_metrics: Dict[str, float], complexity: int, options: FitOptions) -> float:
        cv_rmse = float(cv_metrics.get("rmse", float("inf")))
        return -cv_rmse - float(options.complexity_penalty) * float(complexity)

