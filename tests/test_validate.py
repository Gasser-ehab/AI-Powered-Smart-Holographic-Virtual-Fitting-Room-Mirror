import json

import pytest

from fashion_nlu.data.validate import main, validate_files
from fashion_nlu.paths import DATA_DIR
from fashion_nlu.schema.records import NLUResult, SlotPrediction

EXAMPLES = DATA_DIR / "examples" / "schema_examples.jsonl"


def _good(**overrides):
    rec = {
        "id": "t-1", "text": "Show me black shirts", "intent": "SEARCH_CLOTHING",
        "spans": [{"start": 8, "end": 13, "label": "COLOR", "text": "black", "value": "black"},
                  {"start": 14, "end": 20, "label": "CATEGORY", "text": "shirts", "value": "shirt"}],
        "meta": {"source": "team_written"},
    }
    rec.update(overrides)
    return rec


def _codes(tmp_path, *records):
    path = tmp_path / "d.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
    _, issues = validate_files([path])
    return {(i.level, i.code) for i in issues}


def test_schema_examples_have_no_errors_or_warnings():
    records, issues = validate_files([EXAMPLES])
    assert len(records) == 18
    assert [i for i in issues if i.level != "info"] == []


def test_good_record_is_clean(tmp_path):
    assert _codes(tmp_path, _good()) == set()


@pytest.mark.parametrize("overrides,expected", [
    ({"intent": "BUY_NOW"}, ("error", "UNKNOWN_INTENT")),
    ({"spans": [{"start": 8, "end": 13, "label": "COLOUR", "text": "black", "value": "black"}]},
     ("error", "UNKNOWN_SLOT")),
    ({"spans": [{"start": 9, "end": 14, "label": "COLOR", "text": "black", "value": "black"}]},
     ("error", "OFFSET_MISMATCH")),
    ({"spans": [{"start": 8, "end": 11, "label": "COLOR", "text": "bla", "value": "black"}]},
     ("error", "SPAN_ALIGNMENT")),
    ({"spans": [{"start": 8, "end": 13, "label": "COLOR", "text": "black", "value": "ebony"}]},
     ("error", "INVALID_VALUE")),
    ({"spans": [{"start": 8, "end": 13, "label": "COLOR", "text": "black", "value": "white"}]},
     ("warning", "VALUE_DISAGREES_LEXICON")),
    ({"spans": [{"start": 8, "end": 13, "label": "COLOR", "text": "black"}]},
     ("warning", "MISSING_VALUE")),
    ({"spans": [{"start": 8, "end": 13, "label": "PREFERENCE", "text": "black", "value": "like"}],
      "intent": "SMALL_TALK_HELP"}, ("warning", "SLOT_NOT_ALLOWED")),
    ({"context": {"requires_context": True}}, ("warning", "CONTEXT_WITHOUT_PHENOMENA")),
    ({"expected_action": {"type": "TRY_ON"}}, ("warning", "ACTION_INTENT_MISMATCH")),
    ({"dialogue_id": "d1"}, ("error", "SCHEMA")),
    ({"meta": {"source": "made_up"}}, ("error", "SCHEMA")),
])
def test_detects_problems(tmp_path, overrides, expected):
    assert expected in _codes(tmp_path, _good(**overrides))


def test_duplicate_ids_and_conflicting_labels(tmp_path):
    codes = _codes(tmp_path, _good(), _good(intent="FILTER_PRICE"))
    assert ("error", "DUPLICATE_ID") in codes
    assert ("error", "CONFLICTING_DUPLICATE") in codes


def test_exact_duplicate_same_intent_is_warning(tmp_path):
    codes = _codes(tmp_path, _good(), _good(id="t-2", text="show me  BLACK shirts", spans=[]))
    assert codes == {("warning", "EXACT_DUPLICATE")}


def test_cli_exit_codes(tmp_path):
    assert main([str(EXAMPLES), "--quiet-info"]) == 0
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps(_good(intent="BUY_NOW")), encoding="utf-8")
    assert main([str(bad)]) == 1


def test_nlu_result_slot_values_view():
    result = NLUResult(
        text="Compare the first and third", normalized_text="compare the first and third",
        intent="COMPARE_ITEMS", confidence=0.9, model_name="test", ontology_version="0.1.0",
        slots=[SlotPrediction(label="ITEM_POSITION", text="first", start=12, end=17, value=1),
               SlotPrediction(label="ITEM_POSITION", text="third", start=22, end=27, value=3)],
    )
    assert result.slot_values() == {"item_position": [1, 3]}
