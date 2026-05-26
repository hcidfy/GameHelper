from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Dict, List

import pandas as pd

from ..types import CandidateFormula, Parameter, Vars


@dataclass(frozen=True)
class LinearTemplate:
    id: str = "linear"
    description: str = "y = b0 + Σ bi*xi"
    tags: List[str] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "tags", ["linear"])

    def required_vars(self) -> List[str]:
        return []

    def enumerate_candidates(
        self, available_vars: List[str], constants: Dict[str, float], budget: int
    ) -> List[CandidateFormula]:
        candidates: List[CandidateFormula] = []

        max_terms = int(constants.get("max_linear_terms", 3))
        vars_sorted = sorted(available_vars)

        for k in range(1, max_terms + 1):
            for vars_sel in itertools.combinations(vars_sorted, k):
                params = [Parameter(name="b0", init=0.0)]
                params.extend(Parameter(name=f"b_{v}", init=0.0) for v in vars_sel)
                expr_terms = " + ".join([f"b_{v}*{v}" for v in vars_sel])
                expression = f"y = b0 + {expr_terms}"
                candidates.append(
                    CandidateFormula(
                        template_id=self.id,
                        expression=expression,
                        variables=list(vars_sel),
                        params=params,
                        spec={"vars": list(vars_sel)},
                        complexity=len(params) + len(vars_sel),
                        tags=["linear"],
                    )
                )
                if len(candidates) >= budget:
                    return candidates

        return candidates

    def predict(
        self,
        candidate: CandidateFormula,
        X: Vars,
        param_values: Dict[str, float],
        constants: Dict[str, float],
    ) -> pd.Series:
        y_hat = pd.Series(param_values["b0"], index=next(iter(X.values())).index)
        for v in candidate.spec["vars"]:
            y_hat = y_hat + param_values[f"b_{v}"] * X[v]
        return y_hat

