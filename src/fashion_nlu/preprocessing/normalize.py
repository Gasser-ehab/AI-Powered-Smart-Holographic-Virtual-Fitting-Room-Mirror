"""Offset-preserving text normalisation.

Gold spans are annotated on the *original* text. Models see the *normalised* text. To map a
predicted span back to the original string (for display, for evaluation against gold offsets,
and for letting the user correct a misunderstood command), every normalised character keeps the
index of the original character it came from.

Steps (deliberately conservative — no stemming, no spelling correction, no stop-word removal,
because those would destroy evidence that slot taggers need):
  1. Unicode NFKC per character (full-width letters, ligatures, non-breaking spaces).
  2. Lower-casing.
  3. Typographic unification: curly quotes -> ' or ", en/em dashes -> -, ellipsis -> ...
  4. Whitespace runs collapsed to one space; leading/trailing whitespace removed.
Note: NFKC is applied per character, which differs from whole-string NFKC only for combining
sequences; this is acceptable for English input and keeps offsets exact.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass

_TRANSLATE = {
    "‘": "'", "’": "'", "‚": "'", "′": "'", "`": "'",
    "“": '"', "”": '"', "„": '"', "″": '"',
    "‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-", "−": "-",
    "…": "...",
}


@dataclass(frozen=True)
class NormalizedText:
    original: str
    text: str
    # offsets[i] = index in `original` of the character that produced text[i]
    offsets: tuple[int, ...]

    def to_original_span(self, start: int, end: int) -> tuple[int, int]:
        """Map a [start, end) span in normalised text to the corresponding original span."""
        if not 0 <= start < end <= len(self.text):
            raise ValueError(f"invalid normalised span ({start}, {end}) for text of length {len(self.text)}")
        return self.offsets[start], self.offsets[end - 1] + 1


def normalize_text(text: str) -> NormalizedText:
    chars: list[str] = []
    offsets: list[int] = []
    for i, ch in enumerate(text):
        for out in unicodedata.normalize("NFKC", ch).lower():
            out = _TRANSLATE.get(out, out)
            for c in out:
                chars.append(c)
                offsets.append(i)

    # Collapse whitespace and strip, keeping the offset of the first whitespace char in each run.
    norm_chars: list[str] = []
    norm_offsets: list[int] = []
    pending_space: int | None = None
    for c, off in zip(chars, offsets):
        if c.isspace():
            if pending_space is None:
                pending_space = off
            continue
        if pending_space is not None and norm_chars:
            norm_chars.append(" ")
            norm_offsets.append(pending_space)
        pending_space = None
        norm_chars.append(c)
        norm_offsets.append(off)

    return NormalizedText(original=text, text="".join(norm_chars), offsets=tuple(norm_offsets))
