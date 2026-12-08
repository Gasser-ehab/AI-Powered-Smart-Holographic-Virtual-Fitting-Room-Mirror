"""Inter-annotator agreement between two independently annotated JSONL files (same record ids).

Reports
  * intent: raw agreement and Cohen's kappa
  * requires_context: raw agreement and Cohen's kappa
  * slots: span-level P/R/F1 of annotator B against A (exact start, end and label); F1 is symmetric
  * values: agreement of canonical values on spans both annotators marked identically
and writes every disagreement to a CSV for adjudication.

Run:  python -m fashion_nlu.data.agreement a1.jsonl a2.jsonl --out results/iaa/round1
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from sklearn.metrics import cohen_kappa_score

from fashion_nlu.data.io import read_records


def agreement(path_a: str | Path, path_b: str | Path) -> tuple[dict[str, Any], list[dict[str, str]]]:
    a = {r.id: r for r in read_records(path_a)}
    b = {r.id: r for r in read_records(path_b)}
    ids = sorted(set(a) & set(b))
    if not ids:
        raise ValueError("the two files share no record ids")
    for rid in ids:
        if a[rid].text != b[rid].text:
            raise ValueError(f"{rid}: the annotators saw different texts")

    disagreements: list[dict[str, str]] = []
    tp = fp = fn = 0
    value_match = value_total = 0
    for rid in ids:
        ra, rb = a[rid], b[rid]
        if ra.intent != rb.intent:
            disagreements.append({"id": rid, "type": "intent", "text": ra.text, "A": ra.intent, "B": rb.intent})
        sa = {(s.start, s.end, s.label): s for s in ra.spans}
        sb = {(s.start, s.end, s.label): s for s in rb.spans}
        common = set(sa) & set(sb)
        tp += len(common)
        fp += len(set(sb) - set(sa))
        fn += len(set(sa) - set(sb))
        if set(sa) != set(sb):
            fmt = lambda spans: "; ".join(f"{ra.text[s:e]}={lab}" for s, e, lab in sorted(spans))  # noqa: E731
            disagreements.append({"id": rid, "type": "spans", "text": ra.text, "A": fmt(sa), "B": fmt(sb)})
        for key in common:
            value_total += 1
            if sa[key].value == sb[key].value:
                value_match += 1
            else:
                disagreements.append({"id": rid, "type": "value", "text": ra.text,
                                      "A": json.dumps(sa[key].value), "B": json.dumps(sb[key].value)})

    def kappa(x: list[Any], y: list[Any]) -> float | None:
        return None if len(set(x) | set(y)) < 2 else round(float(cohen_kappa_score(x, y)), 4)

    ia = [a[i].intent for i in ids]
    ib = [b[i].intent for i in ids]
    ca = [a[i].context.requires_context for i in ids]
    cb = [b[i].context.requires_context for i in ids]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    report = {
        "n_items": len(ids),
        "only_in_a": len(set(a) - set(b)),
        "only_in_b": len(set(b) - set(a)),
        "intent": {"agreement": round(sum(x == y for x, y in zip(ia, ib)) / len(ids), 4), "cohen_kappa": kappa(ia, ib)},
        "requires_context": {"agreement": round(sum(x == y for x, y in zip(ca, cb)) / len(ids), 4),
                             "cohen_kappa": kappa(ca, cb)},
        "slots": {"precision_b_vs_a": round(precision, 4), "recall_b_vs_a": round(recall, 4),
                  "f1": round(2 * precision * recall / (precision + recall), 4) if precision + recall else 0.0,
                  "n_spans_a": tp + fn, "n_spans_b": tp + fp},
        "values": {"agreement_on_matched_spans": round(value_match / value_total, 4) if value_total else None,
                   "n_matched_spans": value_total},
        "n_disagreements": len(disagreements),
    }
    return report, disagreements


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("annotator_a")
    parser.add_argument("annotator_b")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    report, disagreements = agreement(args.annotator_a, args.annotator_b)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "agreement.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with open(out / "disagreements.csv", "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["id", "type", "text", "A", "B", "resolution"])
        writer.writeheader()
        for d in disagreements:
            writer.writerow({**d, "resolution": ""})
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
