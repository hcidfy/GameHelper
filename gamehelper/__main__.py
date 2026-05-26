from __future__ import annotations

import argparse
import os

from .datasource import load_dataset_from_file
from .engine import infer_formulas
from .report import export_report_json, format_topk_human_readable
from .types import FieldMapping, FitOptions


def main() -> None:
    ap = argparse.ArgumentParser(prog="gamehelper")
    ap.add_argument("--input", required=True, help="CSV/XLSX 数据文件路径")
    ap.add_argument("--target", required=True, help="目标列名")
    ap.add_argument("--vars", required=True, nargs="+", help="变量映射，形如 var=COL")
    ap.add_argument("--groups", nargs="*", default=[], help="分组列名（可选）")
    ap.add_argument("--weight", default=None, help="权重列名（可选）")
    ap.add_argument("--sheet", default=None, help="Excel sheet_name（可选）")
    ap.add_argument("--out-json", default="out_report.json", help="报告 JSON 输出路径")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--max-candidates", type=int, default=2000)
    ap.add_argument("--budget-per-template", type=int, default=200)
    ap.add_argument("--cv-folds", type=int, default=5)
    ap.add_argument("--split", default="group_kfold", choices=["group_kfold", "kfold"])
    args = ap.parse_args()

    dataset = load_dataset_from_file(
        file_path=args.input,
        target_col=args.target,
        group_cols=args.groups,
        weight_col=args.weight,
        sheet_name=args.sheet,
    )

    var_to_col = {}
    for kv in args.vars:
        var, col = kv.split("=", 1)
        var_to_col[var.strip()] = col.strip()

    mapping = FieldMapping(var_to_col=var_to_col, target_var=args.target)
    options = FitOptions(
        top_k=args.top_k,
        max_candidates=args.max_candidates,
        candidate_budget_per_template=args.budget_per_template,
        cv_folds=args.cv_folds,
        split_strategy=args.split,
    )

    report = infer_formulas(dataset=dataset, mapping=mapping, options=options)
    print(format_topk_human_readable(report))
    export_report_json(report, os.path.abspath(args.out_json))


if __name__ == "__main__":
    main()

