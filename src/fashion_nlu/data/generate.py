"""Template-based corpus generator (source = "template_generated").

Each template is a markup string (see `fashion_nlu.data.markup`) with placeholders such as
{COLOR} or {CATEGORY:pl}. The generator fills placeholders from `fillers.yaml` (or the ontology
lexicon), applies controlled augmentations (politeness, typos, casing, ASR-style), and emits
validated UtteranceRecords whose gold spans, canonical values and expected actions are known by
construction.

Leakage control: every record's `paraphrase_group` is its template id, and the splitter keeps a
template inside one split, so test utterances come from templates never seen in training.

Determinism: each template uses its own RNG seeded with f"{seed}:{template_id}", so adding a
template does not change the output of the others. Template files are append-only: never reorder
or delete entries after a split has been frozen (ids are positional).

Run:  python -m fashion_nlu.data.generate --config configs/corpus.yaml
"""

from __future__ import annotations

import argparse
import math
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml

from fashion_nlu.data.io import write_records
from fashion_nlu.data.markup import Annotated, Literal, Placeholder, Segment, parse_markup
from fashion_nlu.paths import PROJECT_ROOT
from fashion_nlu.preprocessing.normalize import normalize_text
from fashion_nlu.preprocessing.tokenize import tokenize
from fashion_nlu.preprocessing.values import ValueNormalizer
from fashion_nlu.schema.actions import build_expected_action
from fashion_nlu.schema.ontology import Ontology, get_default_ontology
from fashion_nlu.schema.records import (
    ContextInfo,
    DataSource,
    RecordMeta,
    Span,
    UtteranceRecord,
)

IMPERATIVE_VERBS = {
    "show", "find", "give", "get", "try", "put", "make", "change", "compare", "pick", "select", "open",
    "recommend", "suggest", "pair", "search", "switch", "let", "filter", "build", "style", "help", "go",
    "dress", "zoom", "tell", "keep", "match",
}
POLITE_PREFIXES = ["please ", "could you ", "can you ", "would you please ", "kindly "]
POLITE_SUFFIXES = [" please", ", please", " for me please"]
_QWERTY = {
    "a": "qsz", "b": "vgn", "c": "xdv", "d": "sfe", "e": "wrd", "f": "dgr", "g": "fht", "h": "gjy",
    "i": "uok", "j": "hku", "k": "jli", "l": "ko", "m": "nj", "n": "bmh", "o": "ipl", "p": "o", "q": "wa",
    "r": "etf", "s": "adw", "t": "ryg", "u": "yij", "v": "cbf", "w": "qes", "x": "zcs", "y": "tuh", "z": "xa",
}


# --------------------------------------------------------------------------- configuration

@dataclass(frozen=True)
class TemplateSpec:
    id: str
    intent: str
    markup: str
    phenomena: tuple[str, ...]
    tags: tuple[str, ...]
    author: str
    allow_polite: bool = True
    variants_per_text: int = 1  # max augmented variants of one clean realization


@dataclass
class AugmentConfig:
    p_polite: float = 0.25
    p_typo: float = 0.08
    p_asr_style: float = 0.15
    casing: dict[str, float] = field(default_factory=lambda: {"sentence": 0.5, "lower": 0.35, "keep": 0.15})


def load_templates(templates_dir: Path) -> list[TemplateSpec]:
    specs: list[TemplateSpec] = []
    for path in sorted(templates_dir.glob("*.yaml")):
        if path.name == "fillers.yaml":
            continue
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        intent, prefix = raw["intent"], raw["prefix"]
        author = raw.get("author", "LLM-draft")
        allow_polite = bool(raw.get("allow_polite", True))
        variants = int(raw.get("variants_per_text", 1))
        index = 0
        for group in raw["groups"]:
            phenomena = tuple(group.get("context", []))
            group_polite = allow_polite and bool(group.get("polite", True))
            for item in group["templates"]:
                index += 1
                markup, tags = (item, ()) if isinstance(item, str) else (item["t"], tuple(item.get("tags", [])))
                specs.append(TemplateSpec(f"{prefix}-{index:03d}", intent, markup, phenomena, tags, author,
                                          group_polite, variants))
    return specs


# --------------------------------------------------------------------------- filling

class FillerBank:
    """Surface forms for each (slot, variant). Entries may mark the span with [...]: 'a [wedding]'."""

    def __init__(self, fillers_path: Path, ontology: Ontology, normalizer: ValueNormalizer) -> None:
        raw = yaml.safe_load(fillers_path.read_text(encoding="utf-8")) if fillers_path.exists() else {}
        self.ontology = ontology
        self.normalizer = normalizer
        self.config: dict[str, dict[str, list[Any]]] = raw.get("slots", {})
        self.prices: dict[str, Any] = raw.get("prices", {})
        self.plausibility: dict[str, dict[str, list[str]]] = raw.get("plausibility", {})

    def plausible(self, pieces: list["Piece"]) -> bool:
        """Reject attribute/category pairs listed as implausible in fillers.yaml."""
        categories = {p.value for p in pieces if p.label == "CATEGORY"}
        if not categories:
            return True
        for p in pieces:
            rules = self.plausibility.get(p.label or "")
            if not rules:
                continue
            allowed = rules.get(str(p.value), rules.get("*"))
            if allowed is not None and not categories <= set(allowed):
                return False
        return True

    def entries(self, label: str, variant: str) -> list[Any]:
        if label in self.config and variant in self.config[label]:
            return self.config[label][variant]
        slot = self.ontology.slots[label]
        if variant == "default" and slot.values:
            return [s for syns in slot.values.values() for s in syns]
        if variant == "rel" and slot.relative_values:
            return [s for syns in slot.relative_values.values() for s in syns]
        raise KeyError(f"no fillers for {{{label}:{variant}}}")


def _split_entry(entry: str) -> tuple[str, str, str]:
    m = re.fullmatch(r"(.*?)\[([^\]]+)\](.*)", entry)
    return (m.group(1), m.group(2), m.group(3)) if m else ("", entry, "")


_NUMBER_WORDS = {200: "two hundred", 300: "three hundred", 500: "five hundred", 1000: "a thousand",
                 2000: "two thousand", 1500: "fifteen hundred", 250: "two hundred and fifty"}


def sample_price(rng: random.Random, cfg: dict[str, Any]) -> tuple[str, Any]:
    """Return (surface, value) for a price span, e.g. ('1,000 LE', {'amount': 1000, 'currency': 'EGP'})."""
    if rng.random() < cfg.get("p_usd", 0.15):
        amount = rng.choice(cfg.get("usd_amounts", [20, 30, 40, 50, 75, 100, 150]))
        surface = rng.choice([f"${amount}", f"{amount} dollars", f"{amount} USD", f"{amount} bucks"])
        return surface, {"amount": amount, "currency": "USD"}
    amount = rng.choice(cfg.get("egp_amounts", [200, 300, 400, 500, 600, 750, 800, 1000, 1200, 1500, 2000, 2500, 3000]))
    forms = [f"{amount} pounds", f"{amount} LE", f"{amount} EGP", f"{amount}", f"{amount} Egyptian pounds"]
    if amount >= 1000:
        forms.append(f"{amount:,} pounds")
        if amount % 500 == 0:
            k = amount / 1000
            forms.append(f"{k:g}k")
    if amount in _NUMBER_WORDS:
        forms.append(f"{_NUMBER_WORDS[amount]} pounds")
    return rng.choice(forms), {"amount": amount, "currency": "EGP"}


@dataclass
class Piece:
    text: str
    label: Optional[str] = None
    value: Any = None
    role: Optional[str] = None


class TemplateRealizer:
    def __init__(self, bank: FillerBank, normalizer: ValueNormalizer) -> None:
        self.bank = bank
        self.normalizer = normalizer

    def realize(self, segments: list[Segment], rng: random.Random) -> list[Piece]:
        pieces: list[Piece] = []
        used: dict[str, set[str]] = {}
        for seg in segments:
            if isinstance(seg, Literal):
                pieces.append(Piece(seg.text))
            elif isinstance(seg, Annotated):
                value = seg.value if seg.value is not None else self.normalizer.normalize(seg.label, seg.text)
                pieces.append(Piece(seg.text, seg.label, value, seg.role))
            else:
                pieces.extend(self._placeholder(seg, rng, used.setdefault(seg.label, set())))
        return pieces

    def _placeholder(self, ph: Placeholder, rng: random.Random, used: set[str]) -> list[Piece]:
        for _ in range(20):
            if self.bank.ontology.slots[ph.label].value_type == "price":
                surface, value = sample_price(rng, self.bank.prices)
                before, after = "", ""
            else:
                entry = rng.choice(self.bank.entries(ph.label, ph.variant))
                explicit = None
                if isinstance(entry, dict):
                    entry, explicit = entry["t"], entry.get("v")
                before, surface, after = _split_entry(entry)
                value = explicit if explicit is not None else self.normalizer.normalize(ph.label, surface)
                if value is None:
                    raise ValueError(f"filler '{surface}' for {ph.label} has no canonical value; fix fillers.yaml")
            key = repr(value)
            if key not in used:  # repeated slots in one utterance get distinct values
                used.add(key)
                break
        out = [Piece(before)] if before else []
        out.append(Piece(surface, ph.label, value, ph.role))
        if after:
            out.append(Piece(after))
        return out


# --------------------------------------------------------------------------- augmentation

def _typo(word: str, rng: random.Random) -> str:
    i = rng.randrange(1, len(word) - 1)
    op = rng.choice(["swap", "delete", "double", "neighbor"])
    if op == "swap":
        return word[:i] + word[i + 1] + word[i] + word[i + 2:]
    if op == "delete":
        return word[:i] + word[i + 1:]
    if op == "double":
        return word[:i] + word[i] + word[i:]
    ch = word[i].lower()
    return word[:i] + rng.choice(_QWERTY.get(ch, ch)) + word[i + 1:]


def augment(pieces: list[Piece], is_question: bool, cfg: AugmentConfig, rng: random.Random,
            allow_polite: bool = True) -> tuple[list[Piece], list[str]]:
    tags: list[str] = []
    first_word = re.match(r"\s*([A-Za-z']+)", "".join(p.text for p in pieces))
    imperative = bool(first_word) and first_word.group(1).lower() in IMPERATIVE_VERBS

    if allow_polite and not is_question and rng.random() < cfg.p_polite:
        if imperative and rng.random() < 0.6:
            pieces = [Piece(rng.choice(POLITE_PREFIXES))] + pieces
            if pieces[1].label is None:  # lower-case the old first word after a prefix
                pieces[1] = Piece(pieces[1].text[:1].lower() + pieces[1].text[1:])
        else:
            last = pieces[-1]
            if last.label is None and last.text.endswith((".", "!")):
                pieces[-1] = Piece(last.text[:-1])
            pieces = pieces + [Piece(rng.choice(POLITE_SUFFIXES))]
        tags.append("polite")

    if rng.random() < cfg.p_typo:
        candidates = [(k, m) for k, p in enumerate(pieces) for m in re.finditer(r"[A-Za-z]{4,}", p.text)]
        if candidates:
            k, m = rng.choice(candidates)
            p = pieces[k]
            new_text = p.text[:m.start()] + _typo(m.group(), rng) + p.text[m.end():]
            pieces[k] = Piece(new_text, p.label, p.value, p.role)
            tags.append("misspelling")

    if rng.random() < cfg.p_asr_style:
        pieces = [p if p.label else Piece(re.sub(r"[?.!,;:]", "", p.text)) for p in pieces]
        pieces = [Piece(p.text.lower(), p.label, p.value, p.role) for p in pieces]
        tags.append("asr_style")
    else:
        mode = rng.choices(list(cfg.casing), weights=list(cfg.casing.values()))[0]
        if mode == "lower":
            pieces = [Piece(p.text.lower(), p.label, p.value, p.role) for p in pieces]
        elif mode == "sentence":
            for k, p in enumerate(pieces):
                if p.text.strip():
                    stripped = p.text.lstrip()
                    lead = p.text[: len(p.text) - len(stripped)]
                    pieces[k] = Piece(lead + stripped[:1].upper() + stripped[1:], p.label, p.value, p.role)
                    break
    return pieces, tags


_ARTICLE_A = re.compile(r"(^|\s)([aA])(\s+)$")


def fix_articles(pieces: list[Piece]) -> list[Piece]:
    """Turn a literal 'a' into 'an' when the next word starts with a vowel sound ('an orange', 'an XL')."""
    out = list(pieces)
    for k in range(len(out) - 1):
        m = _ARTICLE_A.search(out[k].text)
        if out[k].label is not None or not m:
            continue
        nxt = out[k + 1].text.lstrip()
        if nxt[:1].lower() in "aeio" or nxt[:1] == "X":
            p = out[k]
            out[k] = Piece(p.text[:m.start(2)] + m.group(2) + "n" + m.group(3), p.label, p.value, p.role)
    return out


def assemble(pieces: list[Piece]) -> tuple[str, list[Span]]:
    """Concatenate pieces, collapse whitespace, strip ends, and compute span offsets."""
    chars: list[tuple[str, int]] = []
    for idx, p in enumerate(pieces):
        chars.extend((c, idx) for c in p.text)
    out: list[tuple[str, int]] = []
    for c, idx in chars:
        if c.isspace():
            if not out or out[-1][0] == " ":
                continue
            out.append((" ", idx if pieces[idx].label else -1))
        else:
            out.append((c, idx))
    while out and out[-1][0] == " ":
        out.pop()
    text = "".join(c for c, _ in out)
    spans: list[Span] = []
    k = 0
    while k < len(out):
        idx = out[k][1]
        if idx >= 0 and pieces[idx].label:
            j = k
            while j < len(out) and out[j][1] == idx:
                j += 1
            p = pieces[idx]
            spans.append(Span(start=k, end=j, label=p.label, text=text[k:j], value=p.value, role=p.role))
            k = j
        else:
            k += 1
    return text, spans


# --------------------------------------------------------------------------- driver

def prices_consistent(pieces: list[Piece]) -> bool:
    """A realization with both bounds must have min < max in the same currency."""
    lo = next((p.value for p in pieces if p.label == "PRICE_MIN"), None)
    hi = next((p.value for p in pieces if p.label == "PRICE_MAX"), None)
    if lo is None or hi is None:
        return True
    return lo["currency"] == hi["currency"] and lo["amount"] < hi["amount"]


def generate(config: dict[str, Any], ontology: Ontology | None = None) -> list[UtteranceRecord]:
    ontology = ontology or get_default_ontology()
    normalizer = ValueNormalizer(ontology)
    templates_dir = PROJECT_ROOT / config["templates_dir"]
    bank = FillerBank(templates_dir / "fillers.yaml", ontology, normalizer)
    realizer = TemplateRealizer(bank, normalizer)
    aug = AugmentConfig(**config.get("augment", {}))
    seed = config["seed"]
    target = config["target_per_intent"]
    factor = config.get("max_attempts_factor", 4)

    specs = load_templates(templates_dir)
    by_intent: dict[str, list[TemplateSpec]] = {}
    for spec in specs:
        by_intent.setdefault(spec.intent, []).append(spec)

    seen: set[str] = set()          # final normalised texts (global, across intents)
    clean_seen: dict[str, int] = {}  # clean realization -> number of variants emitted
    records: list[UtteranceRecord] = []
    for intent, intent_specs in by_intent.items():
        if intent not in ontology.intents:
            raise ValueError(f"template intent {intent} not in ontology")
        per_template = max(1, math.ceil(target / len(intent_specs)))
        for spec in intent_specs:
            rng = random.Random(f"{seed}:{spec.id}")
            segments = parse_markup(spec.markup)
            is_question = spec.markup.rstrip().endswith("?")
            made = attempts = 0
            while made < per_template and attempts < per_template * factor:
                attempts += 1
                pieces = fix_articles(realizer.realize(segments, rng))
                if not prices_consistent(pieces) or not bank.plausible(pieces):
                    continue
                # Deduplicate on the clean realization, so augmentation cannot inflate a template's share
                # (otherwise typo variants survive dedup more often than clean ones).
                clean_key = normalize_text(assemble(pieces)[0]).text
                if clean_seen.get(clean_key, 0) >= spec.variants_per_text:
                    continue
                pieces, aug_tags = augment(pieces, is_question, aug, rng, spec.allow_polite)
                text, spans = assemble(pieces)
                key = normalize_text(text).text
                if key in seen:
                    continue
                seen.add(key)
                clean_seen[clean_key] = clean_seen.get(clean_key, 0) + 1
                tags = list(dict.fromkeys(list(spec.tags) + aug_tags))
                if is_question and "question" not in tags:
                    tags.append("question")
                if len([t for t in tokenize(text) if t.text.isalnum()]) <= 4 and "short_command" not in tags:
                    tags.append("short_command")
                made += 1
                records.append(UtteranceRecord(
                    id=f"{spec.id}-{made:02d}",
                    text=text,
                    intent=intent,
                    spans=spans,
                    context=ContextInfo(requires_context=bool(spec.phenomena), phenomena=list(spec.phenomena)),
                    expected_action=build_expected_action(intent, spans),
                    meta=RecordMeta(source=DataSource.TEMPLATE_GENERATED, author=spec.author,
                                    paraphrase_group=spec.id, template_id=spec.id, variation_tags=tags),
                ))
    return records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate the template-based corpus")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "corpus.yaml"))
    args = parser.parse_args(argv)
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    records = generate(config)
    out = PROJECT_ROOT / config["output"]["corpus"]
    write_records(records, out)
    print(f"wrote {len(records)} records -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
