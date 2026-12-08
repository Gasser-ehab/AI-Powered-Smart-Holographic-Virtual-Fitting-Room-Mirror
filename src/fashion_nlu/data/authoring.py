"""Helper for writing annotated examples without hand-counting character offsets.

    make_record("ex-1", "Try the second one", "TRY_ON_ITEM",
                slots=[("second", "ITEM_POSITION")], source="team_written")

Each slot is (surface, label) or (surface, label, value) or (surface, label, value, role).
`surface` must occur in the text; if it occurs more than once, pass ("surface#2", ...) to pick the
2nd occurrence. When `value` is omitted, the ontology value normaliser fills it in, so the
annotator only types values the lexicon cannot infer.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

from fashion_nlu.preprocessing.values import ValueNormalizer
from fashion_nlu.schema.records import (
    ActionFrame,
    ContextInfo,
    DataSource,
    RecordMeta,
    Span,
    UtteranceRecord,
)

_MISSING = object()


def _find(text: str, surface: str) -> tuple[int, int]:
    occurrence = 1
    head, _, tail = surface.rpartition("#")
    if head and tail.isdigit():
        surface, occurrence = head, int(tail)
    start = -1
    for _ in range(occurrence):
        start = text.find(surface, start + 1)
        if start < 0:
            raise ValueError(f"'{surface}' (occurrence {occurrence}) not found in: {text!r}")
    return start, start + len(surface)


def make_record(
    record_id: str,
    text: str,
    intent: str,
    slots: Sequence[tuple[Any, ...]] = (),
    *,
    source: str | DataSource,
    dialogue_id: Optional[str] = None,
    turn_index: Optional[int] = None,
    requires_context: bool = False,
    phenomena: Sequence[str] = (),
    expected_action: Optional[dict[str, Any]] = None,
    normalizer: Optional[ValueNormalizer] = None,
    **meta: Any,
) -> UtteranceRecord:
    normalizer = normalizer or ValueNormalizer()
    spans: list[Span] = []
    for slot in slots:
        surface, label = slot[0], slot[1]
        value = slot[2] if len(slot) > 2 else _MISSING
        role = slot[3] if len(slot) > 3 else None
        start, end = _find(text, surface)
        if value is _MISSING:
            value = normalizer.normalize(label, text[start:end])
        spans.append(Span(start=start, end=end, label=label, text=text[start:end], value=value, role=role))
    return UtteranceRecord(
        id=record_id,
        text=text,
        intent=intent,
        spans=sorted(spans, key=lambda s: s.start),
        dialogue_id=dialogue_id,
        turn_index=turn_index,
        context=ContextInfo(requires_context=requires_context, phenomena=list(phenomena)),
        expected_action=ActionFrame.model_validate(expected_action) if expected_action else None,
        meta=RecordMeta(source=DataSource(source), **meta),
    )
