"""Build data/examples/schema_examples.jsonl.

These examples come from the course brief / research proposal. They illustrate the annotation
schema and are used by unit tests. They are NOT part of the training/evaluation corpus
(meta.source = "schema_example") and must never be counted in dataset statistics.

Run:  python scripts/build_schema_examples.py
"""

from __future__ import annotations

from fashion_nlu.data.authoring import make_record
from fashion_nlu.data.io import write_records
from fashion_nlu.paths import DATA_DIR

SRC = "schema_example"


def build():
    r = []
    # ---------------- single-turn examples (proposal §6.2, Appendix A, project brief)
    r.append(make_record(
        "ex-001", "Show me a black oversized T-shirt", "SEARCH_CLOTHING",
        [("black", "COLOR"), ("oversized", "STYLE"), ("T-shirt", "CATEGORY")], source=SRC,
        expected_action={"type": "SEARCH", "constraints": {"category": "t-shirt", "color": "black", "style": "oversized"}},
        variation_tags=["short_command"]))
    r.append(make_record(
        "ex-002", "Find a red dress", "SEARCH_CLOTHING",
        [("red", "COLOR"), ("dress", "CATEGORY")], source=SRC,
        expected_action={"type": "SEARCH", "constraints": {"category": "dress", "color": "red"}},
        variation_tags=["short_command"]))
    r.append(make_record(
        "ex-003", "Something suitable for winter", "SEARCH_CLOTHING",
        [("winter", "SEASON")], source=SRC,
        expected_action={"type": "SEARCH", "constraints": {"season": "winter"}}))
    r.append(make_record(
        "ex-004", "Can I see it on me?", "TRY_ON_ITEM",
        [("it", "ITEM_REFERENCE")], source=SRC, requires_context=True, phenomena=["deictic_reference"],
        expected_action={"type": "TRY_ON", "targets": [{"kind": "deictic", "value": "current", "scope": "active_item"}]},
        variation_tags=["question", "polite"]))
    r.append(make_record(
        "ex-005", "Not that one, the first", "SELECT_ITEM",
        [("first", "ITEM_POSITION")], source=SRC, requires_context=True, phenomena=["positional_reference"],
        expected_action={"type": "SELECT", "targets": [{"kind": "position", "value": 1}]},
        variation_tags=["negation"],
        notes="'that one' is the rejected item and is not annotated as the target reference"))
    r.append(make_record(
        "ex-006", "Under 1000 pounds", "FILTER_PRICE",
        [("1000 pounds", "PRICE_MAX")], source=SRC, requires_context=True, phenomena=["ellipsis"],
        expected_action={"type": "FILTER", "constraints": {"price_max": {"amount": 1000, "currency": "EGP"}}},
        variation_tags=["price_expression", "short_command"]))
    r.append(make_record(
        "ex-007", "Pair it with white sneakers", "RECOMMEND_OUTFIT",
        [("it", "ITEM_REFERENCE"), ("white", "COLOR"), ("sneakers", "CATEGORY", "sneakers", "target")],
        source=SRC, requires_context=True, phenomena=["deictic_reference"],
        expected_action={"type": "RECOMMEND", "constraints": {"category": "sneakers", "color": "white"},
                         "targets": [{"kind": "deictic", "value": "current", "scope": "active_item"}]}))
    r.append(make_record(
        "ex-008", "What goes with these jeans?", "RECOMMEND_OUTFIT",
        [("these", "ITEM_REFERENCE", "current"), ("jeans", "CATEGORY", "jeans", "base")],
        source=SRC, requires_context=True, phenomena=["deictic_reference"],
        expected_action={"type": "RECOMMEND", "targets": [{"kind": "category", "value": "jeans", "scope": "active_item"}]},
        variation_tags=["question"]))
    r.append(make_record(
        "ex-009", "I don't like this color", "CHANGE_ATTRIBUTE",
        [("don't like", "PREFERENCE"), ("color", "ATTRIBUTE_TARGET")],
        source=SRC, requires_context=True, phenomena=["deictic_reference"],
        expected_action={"type": "MODIFY", "constraints": {"attribute": "color", "preference": "dislike"},
                         "targets": [{"kind": "deictic", "value": "current", "scope": "active_item"}]},
        variation_tags=["negation"]))
    r.append(make_record(
        "ex-010", "Make it larger", "CHANGE_ATTRIBUTE",
        [("it", "ITEM_REFERENCE"), ("larger", "SIZE")],
        source=SRC, requires_context=True, phenomena=["deictic_reference", "relative_attribute"],
        expected_action={"type": "MODIFY", "constraints": {"size": "larger"},
                         "targets": [{"kind": "deictic", "value": "current", "scope": "active_item"}]},
        notes="proposal §6.2 listed CHANGE_SIZE; folded into CHANGE_ATTRIBUTE (guidelines §3)"))
    r.append(make_record(
        "ex-011", "Compare the first and the third one", "COMPARE_ITEMS",
        [("first", "ITEM_POSITION"), ("third", "ITEM_POSITION")],
        source=SRC, requires_context=True, phenomena=["positional_reference"],
        expected_action={"type": "COMPARE", "targets": [{"kind": "position", "value": 1}, {"kind": "position", "value": 3}]}))
    r.append(make_record(
        "ex-012", "Hi, what can you do?", "SMALL_TALK_HELP", [], source=SRC,
        expected_action={"type": "RESPOND"}, variation_tags=["question"]))
    r.append(make_record(
        "ex-013", "Black shirts under 500 pounds please", "SEARCH_CLOTHING",
        [("Black", "COLOR"), ("shirts", "CATEGORY"), ("500 pounds", "PRICE_MAX")], source=SRC,
        expected_action={"type": "SEARCH", "constraints": {"category": "shirt", "color": "black",
                                                           "price_max": {"amount": 500, "currency": "EGP"}}},
        variation_tags=["polite", "price_expression"],
        notes="new category + price -> SEARCH_CLOTHING, not FILTER_PRICE (guidelines §3.2)"))
    r.append(make_record(
        "ex-014", "Try that one", "TRY_ON_ITEM",
        [("that one", "ITEM_REFERENCE")], source=SRC, requires_context=True, phenomena=["deictic_reference"],
        ambiguous=True,
        expected_action={"type": "CLARIFY", "clarification_question": "Which item would you like to try on?"},
        notes="with several results shown and no active item, the reference is unresolvable -> clarify"))

    # ---------------- multi-turn dialogue (project brief §7)
    d = "dlg-ex-01"
    r.append(make_record(
        "ex-101", "Show me black shirts.", "SEARCH_CLOTHING",
        [("black", "COLOR"), ("shirts", "CATEGORY")], source=SRC, dialogue_id=d, turn_index=0,
        expected_action={"type": "SEARCH", "constraints": {"category": "shirt", "color": "black"}}))
    r.append(make_record(
        "ex-102", "Try the second one.", "TRY_ON_ITEM",
        [("second", "ITEM_POSITION")], source=SRC, dialogue_id=d, turn_index=1,
        requires_context=True, phenomena=["positional_reference"],
        expected_action={"type": "TRY_ON", "targets": [{"kind": "position", "value": 2}]}))
    r.append(make_record(
        "ex-103", "Show me something cheaper.", "FILTER_PRICE",
        [("cheaper", "PRICE_RELATIVE")], source=SRC, dialogue_id=d, turn_index=2,
        requires_context=True, phenomena=["relative_price"],
        expected_action={"type": "FILTER", "constraints": {"price_relative": "lower"}}))
    r.append(make_record(
        "ex-104", "Change it to white.", "CHANGE_ATTRIBUTE",
        [("it", "ITEM_REFERENCE"), ("white", "COLOR")], source=SRC, dialogue_id=d, turn_index=3,
        requires_context=True, phenomena=["deictic_reference"],
        expected_action={"type": "MODIFY", "constraints": {"color": "white"},
                         "targets": [{"kind": "deictic", "value": "current", "scope": "active_item"}]}))
    return r


if __name__ == "__main__":
    out = DATA_DIR / "examples" / "schema_examples.jsonl"
    records = build()
    write_records(records, out)
    print(f"wrote {len(records)} records -> {out}")
