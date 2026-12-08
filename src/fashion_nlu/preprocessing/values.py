"""Map a slot's surface text to its canonical ontology value.

Examples:  CATEGORY "Tees" -> "t-shirt";  COLOR "gray" -> "grey";  SIZE "a size up" -> "larger";
PRICE_MAX "1.5k LE" -> {"amount": 1500, "currency": "EGP"};  ITEM_POSITION "the 2nd one" -> 2.

Returns None when the surface form is not covered. That is a *signal*, not an error: the validator
reports annotated values the normaliser disagrees with, which exposes lexicon gaps during annotation.
"""

from __future__ import annotations

import re
from typing import Any, Optional

from fashion_nlu.schema.ontology import Ontology, get_default_ontology, lexical_key

_LEADING_FILLERS = (
    "a", "an", "the", "some", "any", "this", "that", "these", "those", "my", "your", "in", "a pair of", "pair of",
)
_SIZE_PREFIX = re.compile(r"^(?:in\s+)?(?:a\s+)?size\s+", re.I)
_NUMBER_RE = re.compile(r"(?<![\w.])(\d+(?:[.,]\d+)*)\s*(k)?(?![\w])", re.I)

_UNITS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_SCALES = {"hundred": 100, "thousand": 1000}


def _parse_number_token(token: str, has_k: bool) -> float:
    """'1,000' -> 1000; '49.99' -> 49.99; '1.5' + k -> 1500; '1,5' (decimal comma) -> 1.5."""
    if "," in token and "." not in token:
        groups = token.split(",")
        # Thousands separator if every group after the first has exactly 3 digits.
        token = token.replace(",", "") if all(len(g) == 3 for g in groups[1:]) else token.replace(",", ".")
    else:
        token = token.replace(",", "")
    value = float(token)
    return value * 1000 if has_k else value


def words_to_number(words: list[str]) -> Optional[int]:
    """Parse simple English number words: 'five hundred', 'two thousand five hundred', 'a thousand'."""
    total, current, seen = 0, 0, False
    for word in words:
        if word in ("and", "-"):
            continue
        if word == "a" and not seen:
            current, seen = 1, True
            continue
        if word in _UNITS:
            current += _UNITS[word]
        elif word in _TENS:
            current += _TENS[word]
        elif word == "hundred":
            current = max(current, 1) * 100
        elif word == "thousand":
            total += max(current, 1) * 1000
            current = 0
        else:
            return None
        seen = True
    return total + current if seen else None


def _tidy(amount: float) -> float | int:
    return int(amount) if float(amount).is_integer() else round(amount, 2)


class ValueNormalizer:
    def __init__(self, ontology: Ontology | None = None) -> None:
        self.ontology = ontology or get_default_ontology()

    # ------------------------------------------------------------------ public API
    def normalize(self, label: str, surface: str) -> Any:
        slot = self.ontology.slots.get(label)
        if slot is None:
            raise KeyError(f"unknown slot label: {label}")
        if slot.value_type == "price":
            return self.parse_price(surface)
        if slot.value_type == "ordinal":
            return self.parse_ordinal(surface)
        return self._lookup(label, surface, numeric_allowed=slot.numeric_allowed)

    def normalize_in_context(self, label: str, text: str, start: int, end: int) -> Any:
        """Like `normalize`, but may look at the words around the span.

        Only rule so far (guidelines §4.6): "these"/"those" followed by a garment noun ("these jeans")
        means the active item -> `current`; a bare "these"/"those" means the result list -> `all`.
        """
        surface = text[start:end]
        if label == "ITEM_REFERENCE" and lexical_key(surface) in {"these", "those"}:
            nxt = re.match(r"\s*([\w'-]+)", text[end:])
            return "current" if nxt and self.is_category_word(nxt.group(1)) else "all"
        return self.normalize(label, surface)

    def is_category_word(self, word: str) -> bool:
        key = lexical_key(word)
        cats = self.ontology.synonym_index["CATEGORY"]
        return any(c in cats for c in (key, key[:-1] if key.endswith("s") else None,
                                       key[:-2] if key.endswith("es") else None) if c)

    def parse_price(self, surface: str) -> Optional[dict[str, Any]]:
        text = lexical_key(surface)
        amount: Optional[float] = None
        match = _NUMBER_RE.search(text)
        if match:
            amount = _parse_number_token(match.group(1), bool(match.group(2)))
        else:
            words = [w for w in re.findall(r"[a-z]+", text) if w not in self._currency_words()]
            # Try the longest run of number words.
            number_words = [w for w in words if w in _UNITS or w in _TENS or w in _SCALES or w in ("a", "and")]
            has_real_number = any(w in _UNITS or w in _TENS or w in _SCALES for w in number_words)
            parsed = words_to_number(number_words) if has_real_number else None
            amount = float(parsed) if parsed is not None else None
        if amount is None or amount <= 0:
            return None
        return {"amount": _tidy(amount), "currency": self._detect_currency(text)}

    def parse_ordinal(self, surface: str) -> Optional[int]:
        text = lexical_key(surface)
        tokens = re.findall(r"[a-z]+|\d+(?:st|nd|rd|th)?|#", text)
        for tok in tokens:
            if tok in self.ontology.ordinals:
                return self.ontology.ordinals[tok]
        # "number 3", "no. 3", "#3", "item 3", "option two", or a bare "3"
        for i, tok in enumerate(tokens):
            numeric = re.fullmatch(r"(\d+)(?:st|nd|rd|th)?", tok)
            if numeric:
                value = int(numeric.group(1))
                return value if value > 0 else None
            if tok in _UNITS and _UNITS[tok] > 0 and (i > 0 and tokens[i - 1] in {"number", "no", "item", "option", "#"}):
                return _UNITS[tok]
        return None

    # ------------------------------------------------------------------ helpers
    def _currency_words(self) -> set[str]:
        return set(self.ontology.currency_index)

    def _detect_currency(self, text: str) -> str:
        if "$" in text:
            return "USD"
        index = self.ontology.currency_index
        tokens = re.findall(r"[a-z.$]+", text)
        # Check two-word synonyms first ("egyptian pounds").
        for i in range(len(tokens) - 1):
            pair = f"{tokens[i]} {tokens[i + 1]}"
            if pair in index:
                return index[pair]
        for tok in tokens:
            if tok in index:
                return index[tok]
            stripped = tok.rstrip(".")
            if stripped in index:
                return index[stripped]
        return self.ontology.default_currency

    def _lookup(self, label: str, surface: str, numeric_allowed: bool) -> Optional[str]:
        index = self.ontology.synonym_index[label]
        key = lexical_key(surface)
        for candidate in self._candidates(key):
            if candidate in index:
                return index[candidate]
        if numeric_allowed:
            stripped = _SIZE_PREFIX.sub("", key)
            if re.fullmatch(r"\d{1,3}(?:\.5)?", stripped):
                return stripped
            if stripped in index:
                return index[stripped]
        return None

    @staticmethod
    def _candidates(key: str) -> list[str]:
        """Progressively relaxed lookup keys: exact, without leading fillers, singularised."""
        out = [key]
        changed = True
        current = key
        while changed:
            changed = False
            for filler in sorted(_LEADING_FILLERS, key=len, reverse=True):
                if current.startswith(filler + " "):
                    current = current[len(filler) + 1:]
                    out.append(current)
                    changed = True
                    break
        for base in list(out):
            if base.endswith("es"):
                out.append(base[:-2])
            if base.endswith("s"):
                out.append(base[:-1])
        return out
