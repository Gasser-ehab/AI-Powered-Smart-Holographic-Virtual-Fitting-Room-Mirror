"""Inline annotation markup shared by templates and human annotation sheets.

    [surface](LABEL)              annotated span; value inferred by the lexicon normaliser
    [surface](LABEL=value)        annotated span with an explicit canonical value (int if numeric)
    [surface](LABEL@base)         ... with a role (base|target); combinable: [x](LABEL=v@target)
    {LABEL} / {LABEL:variant}     placeholder filled by the template generator (templates only)
    {LABEL:variant@role}

Example:  "Try [it](ITEM_REFERENCE) with {COLOR} {CATEGORY:pl@target}"
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Optional, Union

from fashion_nlu.preprocessing.values import ValueNormalizer
from fashion_nlu.schema.records import Span

_TOKEN = re.compile(
    r"\[(?P<surface>[^\[\]]+)\]\((?P<label>[A-Z_]+)(?:=(?P<value>[^)@]+))?(?:@(?P<role>base|target))?\)"
    r"|\{(?P<plabel>[A-Z_]+)(?::(?P<variant>[a-z_]+))?(?:@(?P<prole>base|target))?\}"
)
_STRAY = re.compile(r"[\[\]{}]")


class MarkupError(ValueError):
    """Malformed markup string."""


@dataclass(frozen=True)
class Literal:
    text: str


@dataclass(frozen=True)
class Annotated:
    text: str
    label: str
    value: Any = None          # None -> infer with the normaliser
    role: Optional[str] = None


@dataclass(frozen=True)
class Placeholder:
    label: str
    variant: str = "default"
    role: Optional[str] = None


Segment = Union[Literal, Annotated, Placeholder]


def _parse_value(raw: Optional[str]) -> Any:
    if raw is None:
        return None
    raw = raw.strip()
    return int(raw) if re.fullmatch(r"-?\d+", raw) else raw


def parse_markup(source: str) -> list[Segment]:
    segments: list[Segment] = []
    pos = 0
    for m in _TOKEN.finditer(source):
        if m.start() > pos:
            segments.append(Literal(source[pos:m.start()]))
        if m.group("surface") is not None:
            surface = m.group("surface")
            if surface != surface.strip():
                raise MarkupError(f"span '[{surface}]' has leading/trailing spaces in: {source!r}")
            segments.append(Annotated(surface, m.group("label"), _parse_value(m.group("value")), m.group("role")))
        else:
            segments.append(Placeholder(m.group("plabel"), m.group("variant") or "default", m.group("prole")))
        pos = m.end()
    if pos < len(source):
        segments.append(Literal(source[pos:]))
    for seg in segments:
        if isinstance(seg, Literal) and _STRAY.search(seg.text):
            raise MarkupError(f"stray bracket in literal text {seg.text!r} of: {source!r}")
    return segments


def strip_markup(source: str) -> str:
    """Plain text of a markup string without placeholders."""
    parts = []
    for seg in parse_markup(source):
        if isinstance(seg, Placeholder):
            raise MarkupError(f"placeholder {{{seg.label}}} in a non-template string: {source!r}")
        parts.append(seg.text)
    return "".join(parts)


def render_annotated(source: str, normalizer: Optional[ValueNormalizer] = None) -> tuple[str, list[Span]]:
    """Turn a placeholder-free markup string into (text, spans) with canonical values filled in."""
    normalizer = normalizer or ValueNormalizer()
    text_parts: list[str] = []
    spans: list[Span] = []
    offset = 0
    for seg in parse_markup(source):
        if isinstance(seg, Placeholder):
            raise MarkupError(f"placeholder {{{seg.label}}} in a non-template string: {source!r}")
        if isinstance(seg, Annotated):
            value = seg.value if seg.value is not None else normalizer.normalize(seg.label, seg.text)
            spans.append(Span(start=offset, end=offset + len(seg.text), label=seg.label, text=seg.text,
                              value=value, role=seg.role))
        text_parts.append(seg.text)
        offset += len(seg.text)
    return "".join(text_parts), spans
