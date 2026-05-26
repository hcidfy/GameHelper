from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import pandas as pd


@dataclass(frozen=True)
class Dataset:
    df: pd.DataFrame
    target: str
    group_cols: List[str] = field(default_factory=list)
    weight_col: Optional[str] = None
    meta: Dict[str, Any] = field(default_factory=dict)


VarTransform = Callable[[pd.Series], pd.Series]


@dataclass(frozen=True)
class FieldMapping:
    var_to_col: Dict[str, str | Tuple[str, VarTransform]]
    target_var: str
    units: Dict[str, str] = field(default_factory=dict)
    constants: Dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class FitOptions:
    max_candidates: int = 20000
    top_k: int = 20
    timeout_per_candidate_s: float = 0.2
    cv_folds: int = 5
    split_strategy: str = "group_kfold"
    robust_loss: str = "huber"
    complexity_penalty: float = 1.0
    stability_bootstrap: int = 0
    random_seed: int = 0
    candidate_budget_per_template: int = 2000
    max_linear_terms: int = 3


@dataclass(frozen=True)
class Parameter:
    name: str
    init: float
    lower: Optional[float] = None
    upper: Optional[float] = None
    frozen: bool = False


@dataclass(frozen=True)
class CandidateFormula:
    template_id: str
    expression: str
    variables: List[str]
    params: List[Parameter]
    spec: Dict[str, Any] = field(default_factory=dict)
    constraints: Dict[str, Any] = field(default_factory=dict)
    tags: List[str] = field(default_factory=list)
    complexity: int = 0


@dataclass(frozen=True)
class FitResult:
    candidate: CandidateFormula
    param_values: Dict[str, float]
    metrics: Dict[str, float]
    cv_metrics: Dict[str, float]
    residual_summary: Dict[str, Any]
    diagnostics: List[str]
    score_total: float


@dataclass(frozen=True)
class InferenceReport:
    dataset_meta: Dict[str, Any]
    mapping: FieldMapping
    options: FitOptions
    top_results: List[FitResult]
    tried: int
    failed: int
    failure_reasons: Dict[str, int]
    next_experiment_suggestions: List[Dict[str, Any]] = field(default_factory=list)


Vars = Dict[str, pd.Series]
Indices = Sequence[int]
Split = Tuple[List[int], List[int]]

