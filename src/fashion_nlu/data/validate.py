"""Validate annotation files against the record schema and the ontology.

Usage:
    python -m fashion_nlu.data.validate data/examples/schema_examples.jsonl [more.jsonl ...] [--strict]

Exit code 1 if any ERROR is found (or any WARNING with --strict). INFO items never fail.

Checks
  schema     JSON parses; record matches UtteranceRecord; ids unique across all files given
  labels     intent and slot labels exist in the ontology; slot allowed for intent (warning)
  offsets    text[start:end] == span.text; spans align to tokens; no overlaps
  values     canonical value valid for the slot type; agreement with the lexicon normaliser
  context    dialogue fields consistent; requires_context has phenomena (warning)
  action     expected_action type agrees with intent (or is CLARIFY)
  corpus     identical normalised text with different intents (error) or same intent (warning)
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Literal, Sequence

from pydantic import ValidationError

from fashion_nlu.data.bio import CharSpan, SpanAlignmentError, spans_to_bio
from fashion_nlu.data.io import iter_jsonl
from fashion_nlu.preprocessing.normalize import normalize_text
from fashion_nlu.preprocessing.tokenize import tokenize
from fashion_nlu.preprocessing.values import ValueNormalizer
from fashion_nlu.schema.ontology import Ontology, get_default_ontology
from fashion_nlu.schema.records import INTENT_TO_ACTION, ActionType, UtteranceRecord

Level = Literal["error", "warning", "info"]


@dataclass(frozen=True)
class Issue:
    level: Level
    code: str
    location: str
    message: str

    def __str__(self) -> str:
        return f"[{self.level.upper():7}] {self.code:24} {self.location}: {self.message}"


def _value_is_valid(ontology: Ontology, label: str, value: Any) -> bool:
    slot = ontology.slots[label]
    if slot.value_type == "price":
        return (
            isinstance(value, dict)
            and set(value) == {"amount", "currency"}
            and isinstance(value["amount"], (int, float))
            and not isinstance(value["amount"], bool)
            and value["amount"] > 0
            and value["currency"] in ontology.currencies
        )
    if slot.value_type == "ordinal":
        return isinstance(value, int) and not isinstance(value, bool) and value != 0
    if not isinstance(value, str):
        return False
    if value in slot.canonical_values:
        return True
    return slot.numeric_allowed and value.replace(".", "", 1).isdigit()


def validate_record(
    record: UtteranceRecord, where: str, ontology: Ontology, normalizer: ValueNormalizer
) -> list[Issue]:
    issues: list[Issue] = []

    def add(level: Level, code: str, message: str) -> None:
        issues.append(Issue(level, code, where, message))

    intent_def = ontology.intents.get(record.intent)
    if intent_def is None:
        add("error", "UNKNOWN_INTENT", f"intent '{record.intent}' is not in the ontology")

    if record.intent == "SMALL_TALK_HELP" and record.spans:
        add("warning", "SLOTS_ON_SMALL_TALK", "SMALL_TALK_HELP records normally carry no slots")

    char_spans: list[CharSpan] = []
    for k, span in enumerate(record.spans):
        tag = f"span[{k}] {span.label} '{span.text}'"
        if span.label not in ontology.slots:
            add("error", "UNKNOWN_SLOT", f"{tag}: slot label not in the ontology")
            continue
        if span.end > len(record.text) or record.text[span.start:span.end] != span.text:
            add("error", "OFFSET_MISMATCH",
                f"{tag}: text[{span.start}:{span.end}] is '{record.text[span.start:span.end]}'")
            continue
        if span.text != span.text.strip():
            add("error", "SPAN_WHITESPACE", f"{tag}: span has leading/trailing whitespace")
        char_spans.append(CharSpan(span.label, span.start, span.end))

        if intent_def is not None and span.label not in intent_def.allowed_slots:
            add("warning", "SLOT_NOT_ALLOWED", f"{tag}: not in allowed_slots of {record.intent}")
        if span.role is not None and span.role not in ontology.slots[span.label].roles:
            add("warning", "ROLE_NOT_ALLOWED", f"{tag}: role '{span.role}' not defined for {span.label}")

        if span.value is None:
            add("warning", "MISSING_VALUE", f"{tag}: no canonical value annotated")
        elif not _value_is_valid(ontology, span.label, span.value):
            add("error", "INVALID_VALUE", f"{tag}: value {span.value!r} is not valid for {span.label}")
        else:
            auto = normalizer.normalize(span.label, span.text)
            if auto is None:
                add("info", "LEXICON_GAP", f"{tag}: lexicon cannot infer a value (annotated {span.value!r})")
            elif auto != span.value:
                add("warning", "VALUE_DISAGREES_LEXICON",
                    f"{tag}: annotated {span.value!r} but lexicon gives {auto!r}")

    try:
        spans_to_bio(tokenize(record.text), char_spans)
    except SpanAlignmentError as exc:
        add("error", "SPAN_ALIGNMENT", str(exc))

    if record.context.requires_context and not record.context.phenomena:
        add("warning", "CONTEXT_WITHOUT_PHENOMENA", "requires_context=true but no phenomena listed")

    if record.expected_action is not None and intent_def is not None:
        expected = INTENT_TO_ACTION.get(record.intent)
        actual = record.expected_action.type
        if actual is not ActionType.CLARIFY and expected is not None and actual is not expected:
            add("warning", "ACTION_INTENT_MISMATCH", f"action {actual.value} unusual for intent {record.intent}")
        if actual is ActionType.CLARIFY and not record.expected_action.clarification_question:
            add("warning", "CLARIFY_WITHOUT_QUESTION", "CLARIFY action has no clarification_question")

    return issues


def validate_files(
    paths: Sequence[str | Path], ontology: Ontology | None = None
) -> tuple[list[UtteranceRecord], list[Issue]]:
    ontology = ontology or get_default_ontology()
    normalizer = ValueNormalizer(ontology)
    records: list[UtteranceRecord] = []
    issues: list[Issue] = []
    seen_ids: dict[str, str] = {}
    by_text: dict[str, list[tuple[str, str]]] = defaultdict(list)

    for path in paths:
        try:
            lines = list(iter_jsonl(path))
        except (OSError, ValueError) as exc:
            issues.append(Issue("error", "UNREADABLE_FILE", str(path), str(exc)))
            continue
        for line_no, obj in lines:
            where = f"{Path(path).name}:{line_no}"
            try:
                record = UtteranceRecord.model_validate(obj)
            except ValidationError as exc:
                first = exc.errors()[0]
                loc = ".".join(str(p) for p in first["loc"])
                issues.append(Issue("error", "SCHEMA", where, f"{loc}: {first['msg']} ({exc.error_count()} error(s))"))
                continue
            where = f"{where} ({record.id})"
            if record.id in seen_ids:
                issues.append(Issue("error", "DUPLICATE_ID", where, f"id already used at {seen_ids[record.id]}"))
            seen_ids[record.id] = where
            issues.extend(validate_record(record, where, ontology, normalizer))
            records.append(record)
            by_text[normalize_text(record.text).text].append((record.intent, where))

    for text, entries in by_text.items():
        if len(entries) < 2:
            continue
        intents = {intent for intent, _ in entries}
        where = "; ".join(w for _, w in entries)
        if len(intents) > 1:
            issues.append(Issue("error", "CONFLICTING_DUPLICATE", where, f"'{text}' labelled {sorted(intents)}"))
        else:
            issues.append(Issue("warning", "EXACT_DUPLICATE", where, f"'{text}' appears {len(entries)} times"))
    return records, issues


def summarize(records: Iterable[UtteranceRecord]) -> str:
    records = list(records)
    intents = Counter(r.intent for r in records)
    slots = Counter(s.label for r in records for s in r.spans)
    sources = Counter(r.meta.source.value for r in records)
    lines = [f"records: {len(records)}", f"sources: {dict(sources)}", "intents:"]
    lines += [f"  {k:20} {v}" for k, v in sorted(intents.items())]
    lines.append("slots:")
    lines += [f"  {k:20} {v}" for k, v in sorted(slots.items())]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("files", nargs="+", help="JSONL annotation files")
    parser.add_argument("--strict", action="store_true", help="treat warnings as failures")
    parser.add_argument("--quiet-info", action="store_true", help="hide INFO items")
    args = parser.parse_args(argv)

    records, issues = validate_files(args.files)
    for issue in issues:
        if args.quiet_info and issue.level == "info":
            continue
        print(issue)
    counts = Counter(i.level for i in issues)
    print(summarize(records))
    print(f"errors: {counts['error']}  warnings: {counts['warning']}  info: {counts['info']}")
    failed = counts["error"] > 0 or (args.strict and counts["warning"] > 0)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
