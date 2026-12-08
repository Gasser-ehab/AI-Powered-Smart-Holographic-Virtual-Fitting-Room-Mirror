import pytest

from fashion_nlu.preprocessing import normalize_text, tokenize


def test_normalization_lowercases_unifies_quotes_and_collapses_spaces():
    n = normalize_text("  I DON’T   like\tthis  colour ")
    assert n.text == "i don't like this colour"


def test_normalization_nfkc_fullwidth():
    assert normalize_text("Ｔ-shirt").text == "t-shirt"  # full-width T


@pytest.mark.parametrize("original", [
    "  Show me a  BLACK T–shirt ",
    "Try the “second” one",
    "Ｔee  shirts please",
])
def test_normalized_spans_map_back_to_original(original):
    n = normalize_text(original)
    assert len(n.offsets) == len(n.text)
    for tok in tokenize(n.text):
        o_start, o_end = n.to_original_span(tok.start, tok.end)
        # The mapped original substring normalises back to the same token.
        assert normalize_text(original[o_start:o_end]).text == tok.text


def test_tokenizer_keeps_compounds_and_numbers_together():
    toks = [t.text for t in tokenize("Don't show T-shirts over 1,000 pounds, or $49.99!")]
    assert toks == ["Don't", "show", "T-shirts", "over", "1,000", "pounds", ",", "or", "$", "49.99", "!"]


def test_token_offsets_slice_back():
    text = "Pair it with white sneakers?"
    for tok in tokenize(text):
        assert text[tok.start:tok.end] == tok.text
