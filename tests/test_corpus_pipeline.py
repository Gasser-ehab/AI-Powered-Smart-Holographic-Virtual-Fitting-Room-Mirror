import csv
import json
import random

import pytest

from fashion_nlu.data.agreement import agreement
from fashion_nlu.data.generate import Piece, assemble, fix_articles, generate, prices_consistent
from fashion_nlu.data.import_markup import import_sheet
from fashion_nlu.data.io import write_records
from fashion_nlu.data.split import assign_groups, group_key, leakage_audit, split_corpus
from fashion_nlu.data.validate import validate_files

CFG = {
    "seed": 7,
    "templates_dir": "data/raw/templates",
    "target_per_intent": 40,
    "max_attempts_factor": 6,
}


@pytest.fixture(scope="module")
def small_corpus():
    return generate(CFG)


def test_generation_is_deterministic(small_corpus):
    again = generate(CFG)
    assert [r.model_dump() for r in again] == [r.model_dump() for r in small_corpus]


def test_generated_corpus_validates_cleanly(small_corpus, tmp_path):
    path = tmp_path / "c.jsonl"
    write_records(small_corpus, path)
    _, issues = validate_files([path])
    assert [i for i in issues if i.level != "info"] == []


def test_generated_records_cover_all_intents_and_are_labelled_synthetic(small_corpus):
    assert len({r.intent for r in small_corpus}) == 8
    assert {r.meta.source.value for r in small_corpus} == {"template_generated"}
    assert all(r.meta.paraphrase_group == r.meta.template_id for r in small_corpus)


def test_no_duplicate_texts(small_corpus):
    texts = [r.text.lower() for r in small_corpus]
    assert len(texts) == len(set(texts))


def test_assemble_collapses_spaces_and_keeps_offsets():
    text, spans = assemble([Piece("  show  me "), Piece("trench coat", "CATEGORY", "coat"), Piece(" ")])
    assert text == "show me trench coat"
    assert [(text[s.start:s.end], s.label) for s in spans] == [("trench coat", "CATEGORY")]


def test_fix_articles():
    out = fix_articles([Piece("Show me a "), Piece("orange", "COLOR", "orange"), Piece(" or a "), Piece("XL", "SIZE", "XL")])
    assert "".join(p.text for p in out) == "Show me an orange or an XL"


def test_price_consistency():
    lo = Piece("500", "PRICE_MIN", {"amount": 500, "currency": "EGP"})
    hi = Piece("200", "PRICE_MAX", {"amount": 200, "currency": "EGP"})
    assert not prices_consistent([lo, Piece(" to "), hi])
    assert prices_consistent([hi])


def test_split_keeps_groups_together_and_is_deterministic(small_corpus, tmp_path):
    ratios = {"train": 0.7, "validation": 0.15, "test": 0.15}
    a1 = assign_groups(small_corpus, ratios, seed=1)
    assert a1 == assign_groups(small_corpus, ratios, seed=1)
    manifest = split_corpus(small_corpus, ratios, seed=1, threshold=0.9, out_dir=tmp_path)
    seen: dict[str, str] = {}
    for split in ("train", "validation", "test"):
        for line in open(tmp_path / f"{split}.jsonl", encoding="utf-8"):
            group = json.loads(line)["meta"]["paraphrase_group"]
            assert seen.setdefault(group, split) == split, f"group {group} in two splits"
    assert set(manifest["files"]) == {"train", "validation", "test"}
    assert all(len(manifest["intent_counts"][s]) == 8 for s in ("train", "validation", "test"))


def test_leakage_audit_flags_identical_text(small_corpus):
    sims = leakage_audit(small_corpus[:50], small_corpus[:3])
    assert all(s > 0.999 for s in sims)


def _write_sheet(path, rows):
    fields = ["id", "author", "scenario_id", "text", "intent", "annotated", "phenomena"]
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def test_import_rejects_markup_that_changes_text(tmp_path):
    sheet = tmp_path / "s.csv"
    _write_sheet(sheet, [{"id": "h1", "author": "A1", "scenario_id": "S08", "text": "try the third one",
                          "intent": "TRY_ON_ITEM", "annotated": "try the [3rd](ITEM_POSITION) one",
                          "phenomena": "positional_reference"}])
    records, errors = import_sheet(sheet, "team_written")
    assert records == [] and "differs" in errors[0]


def test_import_and_agreement(tmp_path):
    base = {"author": "A1", "scenario_id": "S08", "phenomena": "positional_reference"}
    rows_a = [{**base, "id": "h1", "text": "try the third one", "intent": "TRY_ON_ITEM",
               "annotated": "try the [third](ITEM_POSITION) one"},
              {**base, "id": "h2", "text": "the second one", "intent": "SELECT_ITEM",
               "annotated": "the [second](ITEM_POSITION) one"}]
    rows_b = [dict(rows_a[0]), {**rows_a[1], "intent": "TRY_ON_ITEM"}]
    for name, rows in (("a", rows_a), ("b", rows_b)):
        _write_sheet(tmp_path / f"{name}.csv", rows)
        records, errors = import_sheet(tmp_path / f"{name}.csv", "team_written")
        assert not errors
        assert records[0].meta.paraphrase_group == "hum-S08"
        write_records(records, tmp_path / f"{name}.jsonl")
    report, disagreements = agreement(tmp_path / "a.jsonl", tmp_path / "b.jsonl")
    assert report["n_items"] == 2
    assert report["intent"]["agreement"] == 0.5
    assert report["slots"]["f1"] == 1.0
    assert [d["type"] for d in disagreements] == ["intent"]
