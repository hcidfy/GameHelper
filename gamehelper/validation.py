from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .fitters.scipy_ls import ScipyLeastSquaresFitter
from .metrics import mae, r2, rmse
from .templates.base import TemplateRegistry
from .types import CandidateFormula, Dataset, FitOptions, Vars


def _kfold_indices(n: int, k: int, seed: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    rng.shuffle(idx)
    folds = np.array_split(idx, k)
    splits: List[Tuple[np.ndarray, np.ndarray]] = []
    for i in range(k):
        val = folds[i]
        train = np.concatenate([folds[j] for j in range(k) if j != i]) if k > 1 else folds[i]
        splits.append((train, val))
    return splits


def _group_kfold_indices(groups: Sequence[str], k: int, seed: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    folds = np.array_split(uniq, k)
    splits: List[Tuple[np.ndarray, np.ndarray]] = []
    for i in range(k):
        val_groups = set(folds[i].tolist())
        val_mask = np.array([g in val_groups for g in groups], dtype=bool)
        val_idx = np.where(val_mask)[0]
        train_idx = np.where(~val_mask)[0]
        splits.append((train_idx, val_idx))
    return splits


@dataclass(frozen=True)
class GroupKFoldValidator:
    id: str = "group_kfold"

    def validate_and_fit(
        self,
        registry: TemplateRegistry,
        fitter: ScipyLeastSquaresFitter,
        candidate: CandidateFormula,
        X: Vars,
        y: pd.Series,
        weights: Optional[pd.Series],
        dataset: Dataset,
        options: FitOptions,
        constants: Dict[str, float],
    ) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, float], Dict[str, object], List[str]]:
        n = len(y)
        if n < max(3, options.cv_folds):
            pv, train_metrics = fitter.fit(registry, candidate, X, y, weights, options, constants)
            return pv, train_metrics, train_metrics, {"n": n, "residual_rmse": train_metrics["rmse"]}, []

        folds = max(2, int(options.cv_folds))
        if options.split_strategy == "kfold" or not dataset.group_cols:
            splits = _kfold_indices(n, folds, options.random_seed)
        else:
            group_key = dataset.df[dataset.group_cols].astype(str).agg("|".join, axis=1)
            splits = _group_kfold_indices(group_key.to_numpy(), folds, options.random_seed)

        template = registry.get(candidate.template_id)
        y_np = y.to_numpy(dtype=float)
        cv_rmses: List[float] = []
        cv_maes: List[float] = []
        cv_r2s: List[float] = []

        for train_idx, val_idx in splits:
            y_train = y.iloc[train_idx]
            y_val = y.iloc[val_idx]
            X_train = {k: s.iloc[train_idx] for k, s in X.items()}
            X_val = {k: s.iloc[val_idx] for k, s in X.items()}
            w_train = weights.iloc[train_idx] if weights is not None else None

            pv, _ = fitter.fit(registry, candidate, X_train, y_train, w_train, options, constants)
            y_hat_val = template.predict(candidate, X_val, pv, constants).to_numpy(dtype=float)
            y_val_np = y_val.to_numpy(dtype=float)
            cv_rmses.append(rmse(y_val_np, y_hat_val))
            cv_maes.append(mae(y_val_np, y_hat_val))
            cv_r2s.append(r2(y_val_np, y_hat_val))

        pv_full, train_metrics = fitter.fit(registry, candidate, X, y, weights, options, constants)
        y_hat_full = template.predict(candidate, X, pv_full, constants).to_numpy(dtype=float)
        res = y_hat_full - y_np

        cv_metrics = {
            "rmse": float(np.mean(cv_rmses)),
            "mae": float(np.mean(cv_maes)),
            "r2": float(np.mean(cv_r2s)),
        }
        residual_summary = {
            "n": int(n),
            "residual_rmse": rmse(y_np, y_hat_full),
            "residual_mean": float(np.mean(res)),
            "residual_p95_abs": float(np.quantile(np.abs(res), 0.95)),
        }
        diagnostics: List[str] = []
        return pv_full, train_metrics, cv_metrics, residual_summary, diagnostics

