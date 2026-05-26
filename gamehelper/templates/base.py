from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Protocol

import pandas as pd

from ..types import CandidateFormula, Vars


class Template(Protocol):
    id: str
    description: str
    tags: List[str]

    def required_vars(self) -> List[str]: ...

    def enumerate_candidates(
        self, available_vars: List[str], constants: Dict[str, float], budget: int
    ) -> List[CandidateFormula]: ...

    def predict(
        self,
        candidate: CandidateFormula,
        X: Vars,
        param_values: Dict[str, float],
        constants: Dict[str, float],
    ) -> pd.Series: ...


@dataclass
class TemplateRegistry:
    _templates: Dict[str, Template]

    def __init__(self) -> None:
        self._templates = {}

    def register(self, template: Template) -> None:
        self._templates[template.id] = template

    def get(self, template_id: str) -> Template:
        return self._templates[template_id]

    def all(self) -> List[Template]:
        return list(self._templates.values())

