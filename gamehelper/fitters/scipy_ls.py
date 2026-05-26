from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from ..metrics import mae, r2, rmse
from ..templates.base import TemplateRegistry
from ..types import CandidateFormula, FitOptions, Vars


def _loss_name(robust_loss: str) -> str:
    m = {
        "l2": "linear",
        "linear": "linear",
        "huber": "huber",
        "soft_l1": "soft_l1",
        "cauchy": "cauchy",
        "arctan": "arctan",
    }
    return m.get(robust_loss, "huber")


@dataclass(frozen=True)
class ScipyLeastSquaresFitter:
    id: str = "scipy_least_squares"

    def fit(
        self,
        registry: TemplateRegistry,
        candidate: CandidateFormula,
        X: Vars,
        y: pd.Series,
        weights: Optional[pd.Series],
        options: FitOptions,
        constants: Dict[str, float],
    ) -> Tuple[Dict[str, float], Dict[str, float]]:
        template = registry.get(candidate.template_id)
        params = [p for p in candidate.params if not p.frozen]

        if not params:
            y_hat = template.predict(candidate, X, {}, constants).to_numpy(dtype=float)
            y_np = y.to_numpy(dtype=float)
            return {}, {"rmse": rmse(y_np, y_hat), "mae": mae(y_np, y_hat), "r2": r2(y_np, y_hat)}

        x0 = np.array([p.init for p in params], dtype=float)
        lb = np.array([p.lower if p.lower is not None else -np.inf for p in params], dtype=float)
        ub = np.array([p.upper if p.upper is not None else np.inf for p in params], dtype=float)

        index = y.index
        y_np = y.to_numpy(dtype=float)
        w_np = weights.to_numpy(dtype=float) if weights is not None else None
        if w_np is not None:
            w_np = np.sqrt(np.clip(w_np, 0.0, np.inf))

        def residual(vec: np.ndarray) -> np.ndarray:
            pv = {p.name: float(v) for p, v in zip(params, vec)}
            y_hat = template.predict(candidate, X, pv, constants).reindex(index).to_numpy(dtype=float)
            res = y_hat - y_np
            if w_np is not None:
                res = res * w_np
            return res

        result = least_squares(
            residual,
            x0=x0,
            bounds=(lb, ub),
            loss=_loss_name(options.robust_loss),
            max_nfev=2000,
        )

        param_values = {p.name: float(v) for p, v in zip(params, result.x)}
        y_hat = template.predict(candidate, X, param_values, constants).reindex(index).to_numpy(dtype=float)
        metrics = {"rmse": rmse(y_np, y_hat), "mae": mae(y_np, y_hat), "r2": r2(y_np, y_hat)}
        return param_values, metrics

