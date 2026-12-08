"""Checks for the E3 joint model that do not need a GPU (tiny training run on CPU, few examples)."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from fashion_nlu.data.io import read_records  # noqa: E402
from fashion_nlu.models.joint_transformer import IGNORE, JointConfig, JointTransformerNLU  # noqa: E402
from fashion_nlu.paths import DATA_DIR  # noqa: E402

PRETRAINED = "distilbert/distilbert-base-uncased"


@pytest.fixture(scope="module")
def tiny_model():
    try:
        from transformers import AutoTokenizer
        AutoTokenizer.from_pretrained(PRETRAINED)
    except Exception as exc:  # offline and not cached
        pytest.skip(f"pretrained model unavailable: {exc}")
    recs = read_records(DATA_DIR / "examples" / "schema_examples.jsonl")
    single = [r for r in recs if r.dialogue_id is None][:12]
    cfg = JointConfig(pretrained=PRETRAINED, max_epochs=1, patience=1, batch_size=4, fp16=False)
    return JointTransformerNLU("test", cfg, device="cpu").fit(single, single), single


def test_first_subtoken_alignment(tiny_model):
    model, _ = tiny_model
    enc, labels, first = model._encode(["show me t-shirts under 1,000 pounds"],
                                       [["O", "O", "B-CATEGORY", "B-PRICE_MAX", "I-PRICE_MAX", "I-PRICE_MAX"]])
    # one labelled position per word of OUR tokenizer, everything else ignored
    assert len(first[0]) == 6
    assert int((labels[0] != IGNORE).sum()) == 6
    assert labels[0, first[0][2]].item() == model.tag_index["B-CATEGORY"]


def test_predictions_are_well_formed(tiny_model):
    model, recs = tiny_model
    preds = model.predict([r.text for r in recs])
    assert len(preds) == len(recs)
    for r, p in zip(recs, preds):
        assert abs(sum(p.intent_probs.values()) - 1) < 1e-4
        assert all(0 <= s.start < s.end <= len(r.text) for s in p.spans)
        if p.intent == "SMALL_TALK_HELP":
            assert p.spans == []
    cfg = model.config()
    assert cfg["best_epoch"] == 1 and len(cfg["history"]) == 1


def test_save_writes_weights_and_config(tiny_model, tmp_path):
    model, _ = tiny_model
    model.save(tmp_path / "m")
    assert (tmp_path / "m" / "joint_model.pt").exists() and (tmp_path / "m" / "joint_config.json").exists()
