from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from gamehelper import (
    Dataset,
    FieldMapping,
    FitOptions,
    export_report_json,
    format_topk_human_readable,
    infer_formulas,
)


def main() -> None:
    rng = np.random.default_rng(0)
    n = 400
    atk = rng.uniform(80, 500, size=n)
    df = rng.uniform(0, 600, size=n)

    scale = 1.7
    k = 220.0
    bias = 12.0
    y = scale * atk * (k / (k + df)) + bias
    y = y + rng.normal(0, 0.8, size=n)

    data = pd.DataFrame({"ATK": atk, "DEF": df, "damage": y})
    dataset = Dataset(df=data, target="damage", group_cols=[])
    mapping = FieldMapping(var_to_col={"atk": "ATK", "def": "DEF"}, target_var="damage")
    options = FitOptions(top_k=5, max_candidates=200, candidate_budget_per_template=200, cv_folds=5)

    report = infer_formulas(dataset=dataset, mapping=mapping, options=options)
    print(format_topk_human_readable(report))
    export_report_json(report, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "out_report.json")))
    top_ids = [r.candidate.template_id for r in report.top_results]
    assert "def_reduction" in top_ids[:3], top_ids


if __name__ == "__main__":
    main()

