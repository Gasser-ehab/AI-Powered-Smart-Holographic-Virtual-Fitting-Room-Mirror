import pytest

from fashion_nlu.data.bio import CharSpan, SpanAlignmentError, bio_to_spans, spans_to_bio
from fashion_nlu.preprocessing.tokenize import tokenize

TEXT = "Show me a black oversized T-shirt under 500 pounds"
SPANS = [CharSpan("COLOR", 10, 15), CharSpan("STYLE", 16, 25), CharSpan("CATEGORY", 26, 33),
         CharSpan("PRICE_MAX", 40, 50)]


def test_spans_to_bio():
    tags = spans_to_bio(tokenize(TEXT), SPANS)
    assert tags == ["O", "O", "O", "B-COLOR", "B-STYLE", "B-CATEGORY", "O", "B-PRICE_MAX", "I-PRICE_MAX"]


def test_round_trip():
    toks = tokenize(TEXT)
    assert bio_to_spans(toks, spans_to_bio(toks, SPANS)) == SPANS


def test_misaligned_span_raises():
    with pytest.raises(SpanAlignmentError):
        spans_to_bio(tokenize(TEXT), [CharSpan("COLOR", 10, 13)])  # "bla"


def test_overlapping_spans_raise():
    with pytest.raises(SpanAlignmentError):
        spans_to_bio(tokenize(TEXT), [CharSpan("COLOR", 10, 25), CharSpan("STYLE", 16, 25)])


def test_lenient_decoding_of_orphan_and_switching_I_tags():
    toks = tokenize("a b c d")
    spans = bio_to_spans(toks, ["I-COLOR", "I-COLOR", "I-SIZE", "O"])
    assert spans == [CharSpan("COLOR", 0, 3), CharSpan("SIZE", 4, 5)]


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        bio_to_spans(tokenize("a b"), ["O"])
