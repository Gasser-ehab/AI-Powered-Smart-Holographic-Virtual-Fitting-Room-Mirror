"""Import a human annotation sheet (CSV, UTF-8) into validated JSONL records.

Required columns:  id, author, text, intent, annotated
Optional columns:  scenario_id, phenomena (';'-separated), variation_tags (';'-separated),
                   ambiguous (yes/no), multi_intent (yes/no), dialogue_id, turn_index, notes

`annotated` is `text` with inline markup, e.g.  Try the [second](ITEM_POSITION) one
The importer refuses rows where the markup does not reproduce `text` exactly, so annotators
cannot silently edit what the writer typed.

Run:  python -m fashion_nlu.data.import_markup sheet.csv out.jsonl --source team_written
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from fashion_nlu.data.io import write_records
from fashion_nlu.data.markup import MarkupError, render_annotated
from fashion_nlu.preprocessing.values import ValueNormalizer
from fashion_nlu.schema.actions import build_expected_action
from fashion_nlu.schema.records import ContextInfo, DataSource, RecordMeta, UtteranceRecord

_YES = {"y", "yes", "true", "1"}


def _list(cell: str | None) -> list[str]:
    return [x.strip() for x in (cell or "").replace(",", ";").split(";") if x.strip()]


def import_sheet(path: str | Path, source: str) -> tuple[list[UtteranceRecord], list[str]]:
    normalizer = ValueNormalizer()
    records: list[UtteranceRecord] = []
    errors: list[str] = []
    with open(path, encoding="utf-8-sig", newline="") as fh:
        for row_no, row in enumerate(csv.DictReader(fh), start=2):
            where = f"row {row_no} ({row.get('id', '?')})"
            try:
                text, spans = render_annotated(row["annotated"].strip(), normalizer)
                if text != row["text"].strip():
                    raise ValueError(f"markup text {text!r} differs from text column {row['text'].strip()!r}")
                phenomena = _list(row.get("phenomena"))
                intent = row["intent"].strip()
                scenario = (row.get("scenario_id") or "").strip()
                turn = (row.get("turn_index") or "").strip()
                records.append(UtteranceRecord(
                    id=row["id"].strip(),
                    text=text,
                    intent=intent,
                    spans=spans,
                    dialogue_id=(row.get("dialogue_id") or "").strip() or None,
                    turn_index=int(turn) if turn else None,
                    context=ContextInfo(requires_context=bool(phenomena), phenomena=phenomena),
                    expected_action=build_expected_action(intent, spans) if intent else None,
                    meta=RecordMeta(
                        source=DataSource(source),
                        author=(row.get("author") or "").strip() or None,
                        paraphrase_group=f"hum-{scenario}" if scenario else None,
                        variation_tags=_list(row.get("variation_tags")),
                        ambiguous=(row.get("ambiguous") or "").strip().lower() in _YES,
                        multi_intent=(row.get("multi_intent") or "").strip().lower() in _YES,
                        notes=(row.get("notes") or "").strip(),
                    ),
                ))
            except (KeyError, ValueError, MarkupError) as exc:
                errors.append(f"{where}: {exc}")
    return records, errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sheet")
    parser.add_argument("out")
    parser.add_argument("--source", default="team_written", choices=[s.value for s in DataSource])
    args = parser.parse_args(argv)
    records, errors = import_sheet(args.sheet, args.source)
    for e in errors:
        print(e, file=sys.stderr)
    if errors:
        print(f"{len(errors)} row(s) rejected; nothing written", file=sys.stderr)
        return 1
    write_records(records, args.out)
    print(f"wrote {len(records)} records -> {args.out}  (now run: python -m fashion_nlu.data.validate {args.out})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
