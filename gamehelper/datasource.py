from __future__ import annotations

from typing import List, Optional

import pandas as pd

from .types import Dataset


def load_dataset_from_file(
    file_path: str,
    target_col: str,
    group_cols: Optional[List[str]] = None,
    weight_col: Optional[str] = None,
    sheet_name: Optional[str] = None,
) -> Dataset:
    lower = file_path.lower()
    if lower.endswith(".csv"):
        df = pd.read_csv(file_path)
    elif lower.endswith(".xlsx") or lower.endswith(".xls"):
        df = pd.read_excel(file_path, sheet_name=sheet_name)
    else:
        raise ValueError(f"unsupported file type: {file_path}")

    group_cols = group_cols or []
    meta = {"file_path": file_path, "sheet_name": sheet_name}
    return Dataset(df=df, target=target_col, group_cols=group_cols, weight_col=weight_col, meta=meta)

