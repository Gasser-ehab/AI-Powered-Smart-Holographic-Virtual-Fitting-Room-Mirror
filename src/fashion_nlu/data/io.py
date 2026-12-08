"""JSONL reading/writing for annotation records (UTF-8, one JSON object per line)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Iterator

from fashion_nlu.schema.records import UtteranceRecord


def iter_jsonl(path: str | Path) -> Iterator[tuple[int, dict[str, Any]]]:
    """Yield (line_number, object) for each non-blank line. Raises ValueError on invalid JSON."""
    with open(path, encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                yield line_no, json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON ({exc.msg})") from exc


def read_records(path: str | Path) -> list[UtteranceRecord]:
    """Read and schema-parse all records (raises on the first invalid record)."""
    return [UtteranceRecord.model_validate(obj) for _, obj in iter_jsonl(path)]


def write_records(records: Iterable[UtteranceRecord], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for record in records:
            fh.write(json.dumps(record.model_dump(mode="json", exclude_none=True), ensure_ascii=False) + "\n")
