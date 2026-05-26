from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from .types import FitResult, Vars


def suggest_next_experiments(
    top_results: List[FitResult],
    X: Vars,
    n: int = 10,
) -> List[Dict[str, object]]:
    if len(top_results) < 2:
        return []

    vars_union = sorted({v for r in top_results[:2] for v in r.candidate.variables})
    if not vars_union:
        return []

    bounds: Dict[str, Tuple[float, float]] = {}
    for v in vars_union:
        arr = X[v].to_numpy(dtype=float)
        bounds[v] = (float(np.min(arr)), float(np.max(arr)))

    return [{"type": "bounds_probe", "vars": vars_union, "bounds": bounds, "n": int(n)}]

