"""Common interface for every NLU model (rules, classical ML, transformers).

All models are evaluated through `predict`, so the evaluation code is identical for every experiment.
Predicted span *values* are always filled by the shared ontology value normaliser, so differences in
value accuracy come only from differences in span detection.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

from fashion_nlu.preprocessing.values import ValueNormalizer
from fashion_nlu.schema.records import UtteranceRecord


@dataclass(frozen=True)
class PredSpan:
    start: int
    end: int
    label: str
    value: Any = None
    role: Optional[str] = None  # 'base' / 'target' when known (gold); models leave it None


@dataclass
class Prediction:
    intent: str
    spans: list[PredSpan] = field(default_factory=list)
    # Full distribution over intents when the model provides one (needed for calibration / clarification).
    intent_probs: Optional[dict[str, float]] = None

    @property
    def confidence(self) -> Optional[float]:
        return max(self.intent_probs.values()) if self.intent_probs else None


class NLUModel(ABC):
    name: str = "model"

    def fit(self, train: Sequence[UtteranceRecord], validation: Sequence[UtteranceRecord]) -> "NLUModel":
        """Train and tune on train/validation only. Rule models ignore the data."""
        return self

    @abstractmethod
    def predict(self, texts: Sequence[str]) -> list[Prediction]:
        ...

    def config(self) -> dict[str, Any]:
        """Hyper-parameters actually used (saved with every result)."""
        return {}


def attach_values(text: str, spans: Sequence[PredSpan], normalizer: ValueNormalizer) -> list[PredSpan]:
    """Fill missing span values with the shared lexicon normaliser (values a model set itself are kept)."""
    return [s if s.value is not None else PredSpan(s.start, s.end, s.label,
                                                   normalizer.normalize_in_context(s.label, text, s.start, s.end), s.role)
            for s in spans]
