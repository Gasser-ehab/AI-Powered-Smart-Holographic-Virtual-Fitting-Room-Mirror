r"""Freeze the adjudicated human-written test set (protocol step 7).

    .venv\Scripts\python scripts\freeze_human_test.py data\raw\human\annotation_final.csv [more.csv ...]
        [--source team_written|user_study|external_synthetic] [--out data\splits\human_test_v1]

Imports the annotation sheet(s), validates every record (schema, spans, values, duplicates), and writes
`test.jsonl` plus `FROZEN.json` (SHA-256, counts, date). It refuses to run if there are validation errors,
and it never overwrites an existing frozen set: a frozen test set must not change after models have been
evaluated on it. To correct a frozen set, make a new version (human_test_v2) and say why in the paper.

The same freeze is used for the challenge set, which is NOT human data:
    ... data\raw\challenge\challenge_v1_annotation.csv --source external_synthetic --out data\splits\challenge_v1
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from fashion_nlu.data.import_markup import import_sheet
from fashion_nlu.data.io import write_records
from fashion_nlu.data.validate import summarize, validate_files
from fashion_nlu.paths import PROJECT_ROOT


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("sheets", nargs="+", type=Path)
    ap.add_argument("--source", default="team_written", choices=["team_written", "user_study", "external_synthetic"])
    ap.add_argument("--out", type=Path, default=PROJECT_ROOT / "data" / "splits" / "human_test_v1")
    args = ap.parse_args(argv)

    test_path, frozen_path = args.out / "test.jsonl", args.out / "FROZEN.json"
    if frozen_path.exists() or test_path.exists():
        print(f"REFUSED: {args.out} is already frozen. Create a new version instead of overwriting it.")
        return 2

    records, import_errors = [], []
    for sheet in args.sheets:
        recs, errs = import_sheet(sheet, args.source)
        records += recs
        import_errors += [f"{sheet.name}: {e}" for e in errs]
    if import_errors:
        print("\n".join(import_errors))
        print(f"REFUSED: {len(import_errors)} rows could not be imported. Fix the sheet(s) and run again.")
        return 1
    if not records:
        print("REFUSED: no rows found.")
        return 1

    tmp = args.out / "test.jsonl.tmp"
    write_records(records, tmp)
    _, issues = validate_files([tmp])
    for issue in issues:
        if issue.level != "info":
            print(issue)
    errors = [i for i in issues if i.level == "error"]
    if errors:
        tmp.unlink()
        print(f"REFUSED: {len(errors)} validation errors.")
        return 1

    tmp.replace(test_path)
    digest = hashlib.sha256(test_path.read_bytes()).hexdigest()
    info = {
        "frozen_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "sha256": digest,
        "n_records": len(records),
        "sources": dict(Counter(r.meta.source.value for r in records)),
        "authors": dict(Counter(r.meta.author or "?" for r in records)),
        "scenarios": len({r.meta.paraphrase_group for r in records}),
        "intents": dict(sorted(Counter(r.intent for r in records).items())),
        "sheets": [str(s) for s in args.sheets],
        "warnings": sum(1 for i in issues if i.level == "warning"),
        "note": "Frozen before any model was evaluated on it. Do not edit; create a new version instead.",
    }
    frozen_path.write_text(json.dumps(info, indent=2), encoding="utf-8", newline="\n")
    print(summarize(records))
    print(f"frozen: {test_path} (sha256 {digest[:12]}...)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
