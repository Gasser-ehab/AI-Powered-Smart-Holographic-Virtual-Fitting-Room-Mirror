import textwrap

import pytest

from fashion_nlu.schema.ontology import OntologyError, get_default_ontology, load_ontology

PROPOSAL_INTENTS = {
    "SEARCH_CLOTHING", "TRY_ON_ITEM", "CHANGE_ATTRIBUTE", "FILTER_PRICE",
    "RECOMMEND_OUTFIT", "COMPARE_ITEMS", "SELECT_ITEM", "SMALL_TALK_HELP",
}


def test_default_ontology_has_the_eight_proposal_intents():
    assert set(get_default_ontology().intents) == PROPOSAL_INTENTS


def test_required_attribute_slots_exist():
    slots = set(get_default_ontology().slots)
    for required in ["CATEGORY", "COLOR", "STYLE", "SIZE", "PRICE_MIN", "PRICE_MAX", "PRICE_RELATIVE",
                     "SEASON", "ITEM_POSITION", "ITEM_REFERENCE", "PREFERENCE", "ATTRIBUTE_TARGET"]:
        assert required in slots


def test_no_sensitive_attribute_slots():
    # Ethics requirement: the schema must not encode inferred sensitive attributes.
    slots = {s.lower() for s in get_default_ontology().slots}
    assert not slots & {"gender", "age", "ethnicity", "body_type", "weight"}


def test_bio_label_inventory():
    onto = get_default_ontology()
    labels = onto.bio_labels()
    assert labels[0] == "O"
    assert len(labels) == 1 + 2 * len(onto.slots)
    assert "B-CATEGORY" in labels and "I-CATEGORY" in labels


def _write(tmp_path, body: str):
    path = tmp_path / "onto.yaml"
    path.write_text(textwrap.dedent(body), encoding="utf-8")
    return path


def test_conflicting_synonym_is_rejected(tmp_path):
    path = _write(tmp_path, """
        version: "t"
        intents: {A: {allowed_slots: [COLOR]}}
        slots:
          COLOR:
            value_type: categorical
            values: {beige: [khaki], green: [khaki]}
    """)
    with pytest.raises(OntologyError, match="khaki"):
        load_ontology(path)


def test_unknown_slot_in_intent_is_rejected(tmp_path):
    path = _write(tmp_path, """
        version: "t"
        intents: {A: {allowed_slots: [NOPE]}}
        slots:
          COLOR: {value_type: categorical, values: {red: [red]}}
    """)
    with pytest.raises(OntologyError, match="NOPE"):
        load_ontology(path)
