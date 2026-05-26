from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from typing import Any, Dict

from .types import InferenceReport


def _to_jsonable(obj: Any) -> Any:
    if is_dataclass(obj):
        return {k: _to_jsonable(v) for k, v in asdict(obj).items()}
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    return obj


def export_report_json(report: InferenceReport, path: str) -> None:
    payload = _to_jsonable(report)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def format_topk_human_readable(report: InferenceReport) -> str:
    lines = []
    lines.append(f"Top-{len(report.top_results)} formulas")
    for i, fr in enumerate(report.top_results, 1):
        cv_rmse = fr.cv_metrics.get("rmse")
        score = fr.score_total
        lines.append("")
        lines.append(f"[{i}] template={fr.candidate.template_id}  score={score:.6g}  cv_rmse={cv_rmse:.6g}")
        lines.append(fr.candidate.expression)
        if fr.param_values:
            pv = ", ".join(f"{k}={v:.6g}" for k, v in fr.param_values.items())
            lines.append(f"params: {pv}")
        if fr.candidate.variables:
            lines.append(f"vars: {', '.join(fr.candidate.variables)}")
    return "\n".join(lines) + "\n"

