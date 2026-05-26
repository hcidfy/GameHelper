from __future__ import annotations

from typing import Dict, List, Tuple

import pandas as pd

from .types import Dataset, FieldMapping, Vars


def validate_mapping(dataset: Dataset, mapping: FieldMapping) -> List[str]:
    issues: List[str] = []

    if dataset.target not in dataset.df.columns:
        issues.append(f"target_col_not_found: {dataset.target}")

    for var, spec in mapping.var_to_col.items():
        col = spec[0] if isinstance(spec, tuple) else spec
        if col not in dataset.df.columns:
            issues.append(f"var_col_not_found: {var} -> {col}")

    for col in dataset.group_cols:
        if col not in dataset.df.columns:
            issues.append(f"group_col_not_found: {col}")

    if dataset.weight_col and dataset.weight_col not in dataset.df.columns:
        issues.append(f"weight_col_not_found: {dataset.weight_col}")

    return issues


def materialize_variables(dataset: Dataset, mapping: FieldMapping) -> Tuple[Vars, pd.Series, pd.Series | None]:
    X: Dict[str, pd.Series] = {}

    for var, spec in mapping.var_to_col.items():
        if isinstance(spec, tuple):
            col, transform = spec
            X[var] = transform(dataset.df[col])
        else:
            X[var] = dataset.df[spec]

    y = dataset.df[dataset.target]
    w = dataset.df[dataset.weight_col] if dataset.weight_col else None
    return X, y, w

