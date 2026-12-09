"""Freezing and guarding the human test set. The rows below are TEST FIXTURES written for this test, not
human-collected data."""

import csv
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "scripts"))
sys.path.insert(0, str(PROJECT / "experiments"))

import freeze_human_test  # noqa: E402
import run_human_eval  # noqa: E402

HEADER = ["id", "author", "scenario_id", "text", "intent", "annotated", "phenomena", "variation_tags",
          "ambiguous", "multi_intent", "notes"]
ROWS = [
    ["fix-T1-S01-1", "T1", "S01", "show me black jeans", "SEARCH_CLOTHING",
     "show me [black](COLOR) [jeans](CATEGORY)", "", "", "no", "no", "test fixture"],
    ["fix-T1-S08-1", "T1", "S08", "can i see the third one on me", "TRY_ON_ITEM",
     "can i see the [third](ITEM_POSITION) one on me", "positional_reference", "question", "no", "no", "test fixture"],
    ["fix-T2-S01-1", "T2", "S01", "any red dresses under 900 pounds", "SEARCH_CLOTHING",
     "any [red](COLOR) [dresses](CATEGORY) under [900 pounds](PRICE_MAX)", "", "", "no", "no", "test fixture"],
]


def _sheet(path: Path, rows) -> Path:
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(HEADER)
        w.writerows(rows)
    return path


def test_freeze_writes_hash_and_refuses_to_overwrite(tmp_path):
    out = tmp_path / "human_test_v1"
    sheet = _sheet(tmp_path / "final.csv", ROWS)
    assert freeze_human_test.main([str(sheet), "--out", str(out)]) == 0
    info = json.loads((out / "FROZEN.json").read_text(encoding="utf-8"))
    assert info["n_records"] == 3 and info["scenarios"] == 2 and len(info["sha256"]) == 64
    assert freeze_human_test.main([str(sheet), "--out", str(out)]) == 2  # never overwrite a frozen set


def test_freeze_refuses_bad_markup(tmp_path):
    bad = [r[:] for r in ROWS]
    bad[0][5] = "show me [black](COLOR) [jeans](CATEGORY"  # unbalanced markup
    sheet = _sheet(tmp_path / "bad.csv", bad)
    assert freeze_human_test.main([str(sheet), "--out", str(tmp_path / "v1")]) == 1
    assert not (tmp_path / "v1" / "test.jsonl").exists()


def test_eval_refuses_missing_or_edited_test_set(tmp_path):
    out = tmp_path / "human_test_v1"
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(f"test_set: {{name: human_test, path: {(out / 'test.jsonl').as_posix()}}}\n", encoding="utf-8")
    assert run_human_eval.main([str(cfg)]) == 2  # not frozen yet
    freeze_human_test.main([str(_sheet(tmp_path / "final.csv", ROWS)), "--out", str(out)])
    with open(out / "test.jsonl", "a", encoding="utf-8") as fh:
        fh.write("\n")
    assert run_human_eval.main([str(cfg)]) == 1  # hash no longer matches
