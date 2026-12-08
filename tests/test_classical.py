import pytest

from fashion_nlu.data.io import read_records
from fashion_nlu.models.classical import ClassicalNLU, CRFSlotTagger
from fashion_nlu.paths import DATA_DIR

SPLITS = DATA_DIR / "splits" / "synthetic_v1"


@pytest.fixture(scope="module")
def small():
    if not (SPLITS / "train.jsonl").exists():
        pytest.skip("corpus not built")
    train = read_records(SPLITS / "train.jsonl")[:300]
    val = read_records(SPLITS / "validation.jsonl")[:80]
    return train, val


def test_classical_pipeline_predicts_probabilities_and_spans(small):
    train, val = small
    crf = CRFSlotTagger(max_iterations=30)
    model = ClassicalNLU("lr", crf=crf).fit(train, val)
    preds = model.predict(["show me black shirts under 500 pounds", "hello"])
    assert all(abs(sum(p.intent_probs.values()) - 1) < 1e-6 for p in preds)
    assert preds[1].intent != "SMALL_TALK_HELP" or preds[1].spans == []
    cfg = model.config()
    assert cfg["C"] in cfg["C_grid"] and "c1" in cfg["crf"]


def test_svm_reuses_trained_crf(small):
    train, val = small
    crf = CRFSlotTagger(max_iterations=30)
    a = ClassicalNLU("lr", crf=crf).fit(train, val)
    n_tuning = len(crf.tuning)
    b = ClassicalNLU("svm", crf=crf).fit(train, val)
    assert len(crf.tuning) == n_tuning  # not retrained
    assert b.predict(["try the second one"])[0].intent_probs is not None


def test_crf_features_include_lexicon():
    _, feats = CRFSlotTagger().sent_features("black shirt")
    assert feats[0]["lex"] == "B-COLOR" and feats[1]["lex_label"] == "CATEGORY"
