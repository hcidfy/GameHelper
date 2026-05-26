from __future__ import annotations

from typing import Dict, List, Optional

from .fitters import ScipyLeastSquaresFitter
from .mapping import materialize_variables, validate_mapping
from .scoring import DefaultScorer
from .suggestion import suggest_next_experiments
from .templates import DefReductionTemplate, LinearTemplate, Template, TemplateRegistry
from .types import Dataset, FieldMapping, FitOptions, FitResult, InferenceReport
from .validation import GroupKFoldValidator


def infer_formulas(
    dataset: Dataset,
    mapping: FieldMapping,
    templates: Optional[List[Template]] = None,
    fitter: Optional[ScipyLeastSquaresFitter] = None,
    scorer: Optional[DefaultScorer] = None,
    validator: Optional[GroupKFoldValidator] = None,
    options: Optional[FitOptions] = None,
) -> InferenceReport:
    options = options or FitOptions()
    issues = validate_mapping(dataset, mapping)
    if issues:
        raise ValueError("; ".join(issues))

    X, y, w = materialize_variables(dataset, mapping)
    available_vars = sorted(X.keys())

    templates = templates or [DefReductionTemplate(), LinearTemplate()]
    registry = TemplateRegistry()
    for t in templates:
        registry.register(t)

    fitter = fitter or ScipyLeastSquaresFitter()
    scorer = scorer or DefaultScorer()
    validator = validator or GroupKFoldValidator()

    constants: Dict[str, float] = dict(mapping.constants)
    constants.setdefault("max_linear_terms", float(options.max_linear_terms))

    candidates = []
    for t in templates:
        budget = int(options.candidate_budget_per_template)
        candidates.extend(t.enumerate_candidates(available_vars, constants, budget))
        if len(candidates) >= options.max_candidates:
            candidates = candidates[: options.max_candidates]
            break

    tried = 0
    failed = 0
    failure_reasons: Dict[str, int] = {}
    results: List[FitResult] = []

    for cand in candidates:
        tried += 1
        try:
            pv, train_metrics, cv_metrics, residual_summary, diagnostics = validator.validate_and_fit(
                registry=registry,
                fitter=fitter,
                candidate=cand,
                X=X,
                y=y,
                weights=w,
                dataset=dataset,
                options=options,
                constants=constants,
            )

            score_total = scorer.score(cv_metrics=cv_metrics, complexity=cand.complexity, options=options)
            results.append(
                FitResult(
                    candidate=cand,
                    param_values=pv,
                    metrics=train_metrics,
                    cv_metrics=cv_metrics,
                    residual_summary=residual_summary,
                    diagnostics=diagnostics,
                    score_total=score_total,
                )
            )
        except Exception as e:
            failed += 1
            k = type(e).__name__
            failure_reasons[k] = failure_reasons.get(k, 0) + 1

    results.sort(key=lambda r: r.score_total, reverse=True)
    top_results = results[: int(options.top_k)]

    suggestions = suggest_next_experiments(top_results, X, n=10)

    dataset_meta = dict(dataset.meta)
    dataset_meta.update(
        {
            "target_col": dataset.target,
            "group_cols": dataset.group_cols,
            "weight_col": dataset.weight_col,
            "n_rows": int(len(dataset.df)),
        }
    )

    return InferenceReport(
        dataset_meta=dataset_meta,
        mapping=mapping,
        options=options,
        top_results=top_results,
        tried=tried,
        failed=failed,
        failure_reasons=failure_reasons,
        next_experiment_suggestions=suggestions,
    )

