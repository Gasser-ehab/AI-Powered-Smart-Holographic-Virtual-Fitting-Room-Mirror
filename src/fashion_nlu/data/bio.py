"""Conversion between character spans and token-level BIO tags.

Span -> BIO is strict: a span whose boundaries do not coincide with token boundaries raises,
because silently truncating it would corrupt both training labels and evaluation.
BIO -> span decoding is lenient and follows the conlleval convention: an I- tag that does not
continue an entity of the same type starts a new entity.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

from fashion_nlu.preprocessing.tokenize import Token


class SpanAlignmentError(ValueError):
    """A span does not align with token boundaries, or spans overlap."""


@dataclass(frozen=True)
class CharSpan:
    label: str
    start: int
    end: int


def spans_to_bio(tokens: Sequence[Token], spans: Iterable[CharSpan]) -> list[str]:
    tags = ["O"] * len(tokens)
    starts = {t.start: i for i, t in enumerate(tokens)}
    ends = {t.end: i for i, t in enumerate(tokens)}
    for span in sorted(spans, key=lambda s: s.start):
        if span.start not in starts or span.end not in ends:
            raise SpanAlignmentError(
                f"span {span.label}[{span.start}:{span.end}] does not align with token boundaries"
            )
        first, last = starts[span.start], ends[span.end]
        if last < first:
            raise SpanAlignmentError(f"span {span.label}[{span.start}:{span.end}] is empty after tokenisation")
        if any(tags[i] != "O" for i in range(first, last + 1)):
            raise SpanAlignmentError(f"span {span.label}[{span.start}:{span.end}] overlaps another span")
        tags[first] = f"B-{span.label}"
        for i in range(first + 1, last + 1):
            tags[i] = f"I-{span.label}"
    return tags


def bio_to_spans(tokens: Sequence[Token], tags: Sequence[str]) -> list[CharSpan]:
    if len(tokens) != len(tags):
        raise ValueError(f"{len(tokens)} tokens but {len(tags)} tags")
    spans: list[CharSpan] = []
    label: str | None = None
    start = end = 0
    for token, tag in zip(tokens, tags):
        prefix, _, tag_label = tag.partition("-")
        continues = prefix == "I" and label == tag_label
        if label is not None and not continues:
            spans.append(CharSpan(label, start, end))
            label = None
        if prefix in ("B", "I") and not continues:
            label, start = tag_label, token.start
        if label is not None:
            end = token.end
    if label is not None:
        spans.append(CharSpan(label, start, end))
    return spans
