import pytest

from fashion_nlu.data.io import read_records
from fashion_nlu.data.markup import Annotated, Literal, MarkupError, Placeholder, parse_markup, render_annotated
from fashion_nlu.paths import DATA_DIR
from fashion_nlu.schema.actions import build_expected_action
from fashion_nlu.schema.records import ActionType


def test_parse_markup_segments():
    segs = parse_markup("Pair [it](ITEM_REFERENCE) with {COLOR} {CATEGORY:pl@target} [x](ITEM_POSITION=-1@base)")
    assert segs[1] == Annotated("it", "ITEM_REFERENCE")
    assert segs[3] == Placeholder("COLOR")
    assert segs[5] == Placeholder("CATEGORY", "pl", "target")
    assert segs[7] == Annotated("x", "ITEM_POSITION", -1, "base")
    assert isinstance(segs[0], Literal)


@pytest.mark.parametrize("bad", ["show [black(COLOR) shirts", "try {COLOR", "[ black](COLOR)"])
def test_malformed_markup_raises(bad):
    with pytest.raises(MarkupError):
        parse_markup(bad)


def test_render_annotated_offsets_and_values():
    text, spans = render_annotated("show me [black](COLOR) [jeans](CATEGORY) under [800 pounds](PRICE_MAX)")
    assert text == "show me black jeans under 800 pounds"
    assert [(text[s.start:s.end], s.value) for s in spans] == [
        ("black", "black"), ("jeans", "jeans"), ("800 pounds", {"amount": 800, "currency": "EGP"})]


def test_render_rejects_placeholders():
    with pytest.raises(MarkupError):
        render_annotated("show me {COLOR} shirts")


def _action(markup, intent):
    _, spans = render_annotated(markup)
    return build_expected_action(intent, spans)


def test_action_builder_matches_hand_written_schema_examples():
    """The builder must reproduce every non-CLARIFY expected action written by hand in the examples."""
    for rec in read_records(DATA_DIR / "examples" / "schema_examples.jsonl"):
        if rec.expected_action is None or rec.expected_action.type is ActionType.CLARIFY:
            continue
        built = build_expected_action(rec.intent, rec.spans)
        assert built == rec.expected_action, rec.id


def test_dislike_in_search_becomes_exclusion():
    a = _action("I [hate](PREFERENCE) [yellow](COLOR), show me [dresses](CATEGORY)", "SEARCH_CLOTHING")
    assert a.constraints == {"exclude": {"color": "yellow"}, "category": "dress"}


def test_like_in_search_is_a_plain_constraint():
    a = _action("I [love](PREFERENCE) [red](COLOR), show me [dresses](CATEGORY)", "SEARCH_CLOTHING")
    assert a.constraints == {"color": "red", "category": "dress"}


def test_try_on_by_description_has_no_default_target():
    a = _action("Try the [red](COLOR) one", "TRY_ON_ITEM")
    assert a.targets == [] and a.constraints == {"color": "red"}


def test_repeated_slots_become_lists():
    a = _action("Can I see [black](COLOR) or [white](COLOR) [shirts](CATEGORY)?", "SEARCH_CLOTHING")
    assert a.constraints["color"] == ["black", "white"]
