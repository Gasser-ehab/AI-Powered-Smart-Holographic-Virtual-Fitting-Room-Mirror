"""Offset-preserving word tokeniser used for BIO tagging and for the classical baselines.

Design choices (documented because they define the unit of slot annotation):
  * numbers with thousands separators / decimals stay one token:  "1,000", "49.99"
  * hyphenated and apostrophe words stay one token:                "t-shirt", "don't", "off-white"
  * every other non-space, non-word character is its own token:    "$", "?", ","
Transformer models use their own sub-word tokeniser; word-level labels are aligned to sub-words
in the modelling stage.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_TOKEN_RE = re.compile(
    r"\d+(?:[.,]\d+)+"           # 1,000  49.99  1,250.50
    r"|\w+(?:['’-]\w+)*"     # words, t-shirt, don't
    r"|[^\w\s]",                  # single punctuation / symbol
    re.UNICODE,
)


@dataclass(frozen=True)
class Token:
    text: str
    start: int
    end: int  # exclusive


def tokenize(text: str) -> list[Token]:
    return [Token(m.group(), m.start(), m.end()) for m in _TOKEN_RE.finditer(text)]
