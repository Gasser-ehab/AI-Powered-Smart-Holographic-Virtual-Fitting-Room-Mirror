"""Export JSON Schemas of the shared records so non-Python components (React frontend, other
services) can validate payloads against the same contract.

Run:  python scripts/export_json_schema.py   -> data/schema/*.schema.json
"""

from __future__ import annotations

import json

from fashion_nlu.paths import DATA_DIR
from fashion_nlu.schema.records import NLUResult, UtteranceRecord

if __name__ == "__main__":
    out_dir = DATA_DIR / "schema"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, model in {"utterance_record": UtteranceRecord, "nlu_result": NLUResult}.items():
        path = out_dir / f"{name}.schema.json"
        path.write_text(json.dumps(model.model_json_schema(), indent=2) + "\n", encoding="utf-8")
        print(f"wrote {path}")
