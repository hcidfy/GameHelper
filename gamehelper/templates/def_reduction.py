from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import pandas as pd

from ..types import CandidateFormula, Parameter, Vars


@dataclass(frozen=True)
class DefReductionTemplate:
    id: str = "def_reduction"
    description: str = "y = scale * atk * k/(k+def) + bias"
    tags: List[str] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "tags", ["damage", "defense"])

    def required_vars(self) -> List[str]:
        return ["atk", "def"]

    def enumerate_candidates(
        self, available_vars: List[str], constants: Dict[str, float], budget: int
    ) -> List[CandidateFormula]:
        if not all(v in available_vars for v in self.required_vars()):
            return []

        params = [
            Parameter(name="scale", init=1.0, lower=0.0),
            Parameter(name="k", init=100.0, lower=1e-6),
            Parameter(name="bias", init=0.0),
        ]

        return [
            CandidateFormula(
                template_id=self.id,
                expression="y = scale * atk * k/(k+def) + bias",
                variables=["atk", "def"],
                params=params,
                spec={"atk": "atk", "def": "def"},
                complexity=len(params) + 3,
                tags=["damage", "defense"],
            )
        ]

    def predict(
        self,
        candidate: CandidateFormula,
        X: Vars,
        param_values: Dict[str, float],
        constants: Dict[str, float],
    ) -> pd.Series:
        atk = X["atk"]
        df = X["def"]
        k = float(param_values["k"])
        return float(param_values["scale"]) * atk * (k / (k + df)) + float(param_values["bias"])

