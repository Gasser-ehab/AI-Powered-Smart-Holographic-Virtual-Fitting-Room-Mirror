"""Longest-match gazetteer over the ontology lexicon, with price / ordinal / size patterns.

Used two ways:
  * E1 rule baseline: its matches ARE the predicted slots.
  * E2 CRF: its matches become token features ("token is inside a lexicon COLOR match"); the CRF
    learns when to trust them.

Context filters encode annotation conventions from the guidelines (e.g. "this" before an attribute
noun is not an item reference; "too loose" is not a STYLE request; "a second" is not a position).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional, Sequence

from fashion_nlu.preprocessing.normalize import normalize_text
from fashion_nlu.preprocessing.tokenize import Token, tokenize
from fashion_nlu.preprocessing.values import _SCALES, _TENS, _UNITS
from fashion_nlu.schema.ontology import Ontology, get_default_ontology, lexical_key

# When one surface form belongs to several slots, earlier labels win (context filters run first).
LABEL_PRIORITY = [
    "ITEM_REFERENCE", "PREFERENCE", "PRICE_RELATIVE", "CATEGORY", "COLOR", "PATTERN", "MATERIAL", "STYLE",
    "SIZE", "SEASON", "OCCASION", "ATTRIBUTE_TARGET",
]
LEXICON_SLOTS = set(LABEL_PRIORITY)
MAX_NGRAM = 6
DETERMINERS = {"this", "that", "the", "its", "these", "those", "my", "their"}
NUMBER_WORDS = set(_UNITS) | set(_TENS) | set(_SCALES)
POSITION_KEYWORDS = {"number", "item", "option", "#"}
MIN_CUES = ("over", "above", "at least", "more than", "from", "minimum", "starting at", "min")
MAX_OVERRIDE = ("nothing over", "not over", "pay more than", "spend more than", "no more than")
PRICE_CUES = ("under", "below", "less than", "max", "maximum", "up to", "budget is", "budget of", "spend",
              "between", "cost", "costs", "for", "around") + MIN_CUES


@dataclass(frozen=True)
class Match:
    start_tok: int
    end_tok: int  # exclusive
    label: str
    value: object = None


class LexiconMatcher:
    def __init__(self, ontology: Ontology | None = None) -> None:
        self.ontology = ontology or get_default_ontology()
        self.index: dict[str, list[str]] = {}
        for label in LABEL_PRIORITY:
            for key in self.ontology.synonym_index[label]:
                if len(key) == 1:  # single letters (s/m/l) only via "size X"
                    continue
                if label == "PREFERENCE" and key.startswith("i "):
                    continue  # guidelines: the pronoun is not part of the span ("I [love] navy")
                self.index.setdefault(key, []).append(label)
        self.currency_words = set(self.ontology.currency_index) | {"egyptian"}

    # ------------------------------------------------------------------ public
    def tokens(self, text: str) -> tuple[list[Token], list[str]]:
        toks = tokenize(text)
        return toks, [normalize_text(t.text).text for t in toks]

    def match(self, text: str) -> tuple[list[Token], list[Match]]:
        toks, low = self.tokens(text)
        taken = [False] * len(toks)
        matches: list[Match] = []

        def claim(m: Optional[Match]) -> None:
            if m and not any(taken[m.start_tok:m.end_tok]):
                for k in range(m.start_tok, m.end_tok):
                    taken[k] = True
                matches.append(m)

        # 1. patterns that consume digits/keywords first: sizes, positions, prices
        for m in self._sizes(low):
            claim(m)
        for m in self._positions(low, taken):
            claim(m)
        for m in self._prices(low, taken):
            claim(m)
        # 2. lexicon, longest match first, left to right
        i = 0
        while i < len(toks):
            if taken[i]:
                i += 1
                continue
            found = None
            for n in range(min(MAX_NGRAM, len(toks) - i), 0, -1):
                if any(taken[i:i + n]):
                    continue
                key = lexical_key(" ".join(low[i:i + n]))
                labels = self.index.get(key) or self._plural_category(key)
                if labels:
                    label = self._choose(labels, low, i, i + n)
                    if label:
                        found = Match(i, i + n, label)  # values: shared normaliser (attach_values)
                        break
            if found:
                claim(found)
                i = found.end_tok
            else:
                i += 1
        # 3. bare ordinals ("the second one") after the lexicon, so "the last one i tried" wins
        for m in self._ordinals(low, taken):
            claim(m)
        return toks, sorted(matches, key=lambda m: m.start_tok)

    # ------------------------------------------------------------------ helpers
    def _plural_category(self, key: str) -> list[str]:
        cat = self.ontology.synonym_index["CATEGORY"]
        for cand in (key[:-2] if key.endswith("es") else None, key[:-1] if key.endswith("s") else None):
            if cand and cand in cat:
                return ["CATEGORY"]
        return []

    def _choose(self, labels: list[str], low: list[str], i: int, j: int) -> Optional[str]:
        prev = low[i - 1] if i > 0 else ""
        prev2 = " ".join(low[max(0, i - 2):i])
        nxt = low[j] if j < len(low) else ""
        surface = " ".join(low[i:j])
        ok = []
        for label in labels:
            if label == "ITEM_REFERENCE":
                if surface in {"this", "that", "other", "the other"} and nxt and self._is_label(nxt, "ATTRIBUTE_TARGET"):
                    continue  # "this color" / "other colors": not a garment reference
                if surface == "it" and prev in {"keep", "make"} and nxt in {"under", "below"}:
                    continue
                if prev == "not":
                    continue  # "not that one, the 4th": the rejected item is not annotated (guidelines)
                if surface in {"that", "which"} and prev and (self._is_label(prev, "CATEGORY") or self._plural_category(prev)):
                    continue  # relative pronoun: "any coats that would match"
                if surface in {"all", "both"} and nxt not in {"", "?", ".", "!"} and not prev.startswith("compare"):
                    continue
            if label == "PREFERENCE" and surface in {"like", "love", "prefer"}:
                if prev in {"would", "i'd", "you'd", "look", "looks", "looking", "something"} or prev2.endswith("would"):
                    continue
                if prev not in {"i", "really", "we", "also", "do"}:
                    continue
            if label in {"STYLE", "SIZE"} and prev == "too":
                continue  # "too tight" / "too loose" describe a fit problem, not a requested value
            if label == "OCCASION" and surface in {"work", "business"} and prev not in {"for", "to", "at"}:
                continue
            if label == "OCCASION" and surface in {"everyday", "daily"} and prev not in {"for", "to"}:
                continue
            if label == "PRICE_RELATIVE" and surface == "budget" and (prev in {"my", "the", "a", "our", "your"} or nxt in {"is", "of"}):
                continue  # "my budget is 500": the amount is the slot, not the word "budget"
            if label == "ATTRIBUTE_TARGET" and surface.startswith("cost") and prev in {"that", "which", "they", "it"}:
                continue  # relative clause verb: "shirts that cost less than ..."
            if label == "ATTRIBUTE_TARGET" and prev not in DETERMINERS and prev2 not in {"the price", "of the"}:
                if not (prev in {"change", "switch", "compare"}):
                    continue
            ok.append(label)
        if not ok:
            return None
        # A determiner before an attribute noun prefers ATTRIBUTE_TARGET ("this print").
        if "ATTRIBUTE_TARGET" in ok and prev in DETERMINERS:
            return "ATTRIBUTE_TARGET"
        if "OCCASION" in ok and prev in {"for", "to"}:
            return "OCCASION"
        return min(ok, key=LABEL_PRIORITY.index)

    def _is_label(self, word: str, label: str) -> bool:
        return label in self.index.get(lexical_key(word), [])

    def _sizes(self, low: list[str]) -> list[Match]:
        out = []
        for i in range(len(low) - 1):
            if low[i] == "size" and (low[i + 1] in {"xs", "s", "m", "l", "xl", "xxl", "2xl"} or re.fullmatch(r"\d{2}", low[i + 1])):
                out.append(Match(i, i + 2, "SIZE"))
        return out

    def _positions(self, low: list[str], taken: list[bool]) -> list[Match]:
        out = []
        for i in range(len(low) - 1):
            if low[i] in POSITION_KEYWORDS and (low[i + 1].isdigit() or low[i + 1] in _UNITS):
                out.append(Match(i, i + 2, "ITEM_POSITION"))
        return out

    def _ordinals(self, low: list[str], taken: list[bool]) -> list[Match]:
        out = []
        for i, w in enumerate(low):
            if taken[i] or not (w in self.ontology.ordinals or re.fullmatch(r"\d+(?:st|nd|rd|th)", w)):
                continue
            prev = low[i - 1] if i else ""
            if prev in {"a", "at"}:  # "wait a second", "at first"
                continue
            out.append(Match(i, i + 1, "ITEM_POSITION"))
        return out

    def _number_run(self, low: list[str], i: int) -> int:
        """Length of a price amount starting at token i (digits, '1.5' 'k', or number words)."""
        if re.fullmatch(r"\d+(?:[.,]\d+)*", low[i]):
            return 2 if i + 1 < len(low) and low[i + 1] == "k" else 1
        if re.fullmatch(r"\d+k", low[i]):
            return 1
        n = 0
        while i + n < len(low) and (low[i + n] in NUMBER_WORDS or (n and low[i + n] == "and") or (n == 0 and low[i] == "a")):
            n += 1
        while n and low[i + n - 1] in {"and", "a"}:
            n -= 1
        has_number = any(w in NUMBER_WORDS for w in low[i:i + n])
        return n if has_number and not (n == 1 and low[i] in _UNITS and _UNITS[low[i]] < 10) else 0

    def _prices(self, low: list[str], taken: list[bool]) -> list[Match]:
        out: list[Match] = []
        i = 0
        while i < len(low):
            if taken[i]:
                i += 1
                continue
            start = i
            dollar = low[i] == "$"
            j = i + 1 if dollar else i
            if j >= len(low):
                break
            n = self._number_run(low, j)
            if not n:
                i += 1
                continue
            end = j + n
            currency = False
            if end < len(low) and low[end] in self.currency_words:
                end += 2 if low[end] == "egyptian" and end + 1 < len(low) and low[end + 1].startswith("pound") else 1
                currency = True
            before = " ".join(low[max(0, start - 3):start])
            if not (dollar or currency or any(before.endswith(c) for c in PRICE_CUES) or self._after_between(low, start)):
                i = end
                continue
            out.append(Match(start, end, self._bound(low, start)))
            i = end
        return out

    @staticmethod
    def _after_between(low: list[str], start: int) -> bool:
        return start >= 2 and low[start - 1] in {"and", "to"} and "between" in low[:start] or (
            start >= 1 and low[start - 1] == "to" and "from" in low[:start])

    @staticmethod
    def _bound(low: list[str], start: int) -> str:
        before = " ".join(low[max(0, start - 4):start])
        if any(before.endswith(c) for c in MAX_OVERRIDE):
            return "PRICE_MAX"
        if start >= 1 and low[start - 1] == "between":
            return "PRICE_MIN"
        if start >= 1 and low[start - 1] in {"and", "to"} and ("between" in low[:start] or "from" in low[:start]):
            return "PRICE_MAX"
        if any(before.endswith(c) for c in MIN_CUES):
            return "PRICE_MIN"
        return "PRICE_MAX"


def matches_to_char_spans(tokens: Sequence[Token], matches: Sequence[Match]):
    return [(tokens[m.start_tok].start, tokens[m.end_tok - 1].end, m.label, m.value) for m in matches]
