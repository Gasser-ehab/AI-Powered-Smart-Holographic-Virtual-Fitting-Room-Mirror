import pytest

from fashion_nlu.data.io import read_records
from fashion_nlu.models.lexicon_matcher import LexiconMatcher, matches_to_char_spans
from fashion_nlu.models.rules import RuleBasedNLU
from fashion_nlu.paths import DATA_DIR


@pytest.fixture(scope="module")
def model():
    return RuleBasedNLU()


def spans(text):
    m = LexiconMatcher()
    toks, matches = m.match(text)
    return [(text[s:e], lab) for s, e, lab, _ in matches_to_char_spans(toks, matches)]


@pytest.mark.parametrize("text,expected", [
    ("show me black shirts under 500 pounds", [("black", "COLOR"), ("shirts", "CATEGORY"), ("500 pounds", "PRICE_MAX")]),
    ("between 200 and 800 egp", [("200", "PRICE_MIN"), ("800 egp", "PRICE_MAX")]),
    ("try number 3", [("number 3", "ITEM_POSITION")]),
    ("not that one, the 2nd", [("2nd", "ITEM_POSITION")]),
    ("i don't like this color", [("don't like", "PREFERENCE"), ("color", "ATTRIBUTE_TARGET")]),
    ("any coats that would match", [("coats", "CATEGORY")]),
    ("my budget is 1000 egp", [("1000 egp", "PRICE_MAX")]),
    ("wait a second", []),
])
def test_matcher_spans(text, expected):
    assert spans(text) == expected


@pytest.mark.parametrize("text,intent", [
    ("How does the virtual try-on work?", "SMALL_TALK_HELP"),
    ("go with the third", "SELECT_ITEM"),
    ("which sneakers go well with a red jumper?", "RECOMMEND_OUTFIT"),
    ("show me hoodies that cost less than 1200 pounds", "SEARCH_CLOTHING"),
    ("too expensive", "FILTER_PRICE"),
    ("the burgundy one, please", "SELECT_ITEM"),
    ("show the first one in size 38", "CHANGE_ATTRIBUTE"),
])
def test_intent_rules(model, text, intent):
    assert model.predict_one(text).intent == intent


def test_schema_examples_all_correct(model):
    recs = read_records(DATA_DIR / "examples" / "schema_examples.jsonl")
    preds = model.predict([r.text for r in recs])
    assert [p.intent for p in preds] == [r.intent for r in recs]


def test_small_talk_has_no_slots(model):
    assert model.predict_one("good evening").spans == []


def test_no_confidence(model):
    assert model.predict_one("show me shirts").confidence is None
