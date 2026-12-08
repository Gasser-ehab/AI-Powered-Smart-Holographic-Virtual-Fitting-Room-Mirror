"""Deterministic mapping (intent, slots) -> symbolic action frame.

This is the context-free part of pipeline step 8. It produces *catalogue-independent* targets
(position 2, "current" item, the base garment); the dialogue manager later resolves them to item IDs.
Used to (a) derive gold `expected_action` for generated data, (b) build the system's action from
NLU predictions, so both follow exactly the same rules.

Rules
  * Slot -> constraint key: CATEGORY->category, COLOR->color, ..., PRICE_MAX->price_max,
    ATTRIBUTE_TARGET->attribute, PREFERENCE->preference. Repeated slots become lists.
  * ITEM_POSITION -> ItemRef(position). ITEM_REFERENCE -> ItemRef(deictic) with scope:
    current->active_item, previous->history, other/all->last_results.
  * A CATEGORY with role=base becomes ItemRef(category, scope=active_item) and absorbs a
    deictic 'current' reference ("these jeans" is one referent, not two).
  * SEARCH: "I don't like/hate X" puts the first attribute after the preference into
    constraints["exclude"]; "I love X" keeps X as a normal constraint.
  * TRY_ON with no explicit target and no descriptive constraint, and MODIFY with no explicit
    target, default to the active item.
"""

from __future__ import annotations

from typing import Any, Protocol, Sequence

from fashion_nlu.schema.records import INTENT_TO_ACTION, ActionFrame, ActionType, ItemRef

SLOT_TO_KEY = {
    "CATEGORY": "category", "COLOR": "color", "STYLE": "style", "SIZE": "size", "MATERIAL": "material",
    "PATTERN": "pattern", "SEASON": "season", "OCCASION": "occasion", "PRICE_MIN": "price_min",
    "PRICE_MAX": "price_max", "PRICE_RELATIVE": "price_relative", "ATTRIBUTE_TARGET": "attribute",
    "PREFERENCE": "preference",
}
_EXCLUDABLE = {"COLOR", "STYLE", "MATERIAL", "PATTERN", "CATEGORY"}
_REFERENCE_SCOPE = {"current": "active_item", "previous": "history", "other": "last_results", "all": "last_results"}


class SpanLike(Protocol):
    start: int
    label: str
    value: Any
    role: Any


def _add(constraints: dict[str, Any], key: str, value: Any) -> None:
    if key not in constraints:
        constraints[key] = value
    elif isinstance(constraints[key], list):
        constraints[key].append(value)
    else:
        constraints[key] = [constraints[key], value]


def build_expected_action(intent: str, spans: Sequence[SpanLike]) -> ActionFrame:
    action_type = INTENT_TO_ACTION[intent]
    ordered = sorted(spans, key=lambda s: s.start)
    constraints: dict[str, Any] = {}
    targets: list[ItemRef] = []
    has_base = any(s.label == "CATEGORY" and s.role == "base" for s in ordered)

    excluded_idx: set[int] = set()
    if action_type is ActionType.SEARCH:
        for i, span in enumerate(ordered):
            if span.label == "PREFERENCE":
                nxt = next((j for j in range(i + 1, len(ordered)) if ordered[j].label in _EXCLUDABLE), None)
                if nxt is not None and span.value == "dislike":
                    excluded_idx.add(nxt)
                excluded_idx.add(i)  # the preference itself is consumed

    for i, span in enumerate(ordered):
        if action_type is ActionType.SEARCH and span.label == "PREFERENCE":
            continue
        if i in excluded_idx:
            exclude = constraints.setdefault("exclude", {})
            _add(exclude, SLOT_TO_KEY[span.label], span.value)
            continue
        if span.label == "ITEM_POSITION":
            targets.append(ItemRef(kind="position", value=span.value, scope="last_results"))
        elif span.label == "ITEM_REFERENCE":
            if has_base and span.value == "current":
                continue
            value = span.value if span.value is not None else "current"
            targets.append(ItemRef(kind="deictic", value=value, scope=_REFERENCE_SCOPE.get(value, "last_results")))
        elif span.label == "CATEGORY" and span.role == "base":
            targets.append(ItemRef(kind="category", value=span.value, scope="active_item"))
        elif span.label in SLOT_TO_KEY:
            _add(constraints, SLOT_TO_KEY[span.label], span.value)

    if not targets:
        descriptive = any(k in constraints for k in ("color", "style", "pattern", "material", "category"))
        if action_type is ActionType.MODIFY or (action_type is ActionType.TRY_ON and not descriptive):
            targets.append(ItemRef(kind="deictic", value="current", scope="active_item"))

    return ActionFrame(type=action_type, constraints=constraints, targets=targets)
