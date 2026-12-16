r"""Breakdown of the challenge-set run: known vs unknown vocabulary, per intent, and two sensitivity checks.

    .venv\Scripts\python experiments\analyze_challenge.py

Uses the saved predictions only (no model is run). "Unknown" spans are gold spans whose words have no canonical value in
the ontology (e.g. "velvet", "jumpsuit"). Seeds of one family are averaged. Writes breakdown__challenge_test.json.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict

import numpy as np

from analyze_run import family_of, load_preds
from fashion_nlu.data.io import read_records
from fashion_nlu.evaluation.metrics import frame_accuracy, intent_accuracy_metric, slot_f1_metric
from fashion_nlu.paths import PROJECT_ROOT

RUN = PROJECT_ROOT / "results" / "challenge" / "challenge_v1"
TEST = PROJECT_ROOT / "data" / "splits" / "challenge_v1" / "test.jsonl"


def main() -> None:
    recs = read_records(TEST)
    out: dict = defaultdict(lambda: defaultdict(list))
    confusions: dict[str, Counter] = defaultdict(Counter)
    for f in sorted((RUN / "predictions").glob("*__challenge_test.jsonl")):
        fam = family_of(f.name.split("__")[0])
        by_id = load_preds(f)
        preds = [by_id[r.id] for r in recs]
        hit = {True: [0, 0], False: [0, 0]}
        for r, p in zip(recs, preds):
            found = {(s.start, s.end, s.label) for s in p.spans}
            for s in r.spans:
                known = s.value is not None
                hit[known][1] += 1
                hit[known][0] += (s.start, s.end, s.label) in found
            if r.intent != p.intent:
                confusions[fam][f"{r.intent} -> {p.intent}"] += 1
        row = out[fam]
        row["recall_known_words"].append(hit[True][0] / hit[True][1])
        row["recall_unknown_words"].append(hit[False][0] / hit[False][1])
        for intent in sorted({r.intent for r in recs}):
            idx = [i for i, r in enumerate(recs) if r.intent == intent]
            row[f"intent_accuracy__{intent}"].append(float(np.mean([preds[i].intent == intent for i in idx])))
        subsets = {
            "excluding_ambiguous": [i for i, r in enumerate(recs) if not r.meta.ambiguous],
            "all_words_known": [i for i, r in enumerate(recs) if all(s.value is not None for s in r.spans)],
            "document_rows": [i for i, r in enumerate(recs) if r.id.startswith("chal-doc")],
            "handwritten_only_rows": [i for i, r in enumerate(recs) if r.id.startswith("chal-page")],
        }
        for name, idx in subsets.items():
            rs, ps = [recs[i] for i in idx], [preds[i] for i in idx]
            row[f"{name}__n"].append(len(idx))
            row[f"{name}__intent_accuracy"].append(intent_accuracy_metric(rs, ps))
            row[f"{name}__slot_f1"].append(slot_f1_metric(rs, ps))
            row[f"{name}__frame_accuracy"].append(frame_accuracy(rs, ps))
    spans = [s for r in recs for s in r.spans]
    result = {
        "n_utterances": len(recs), "n_spans": len(spans),
        "n_unknown_spans": sum(s.value is None for s in spans),
        "families": {fam: {k: float(np.mean(v)) for k, v in row.items()} for fam, row in out.items()},
        "top_confusions_summed_over_seeds": {fam: c.most_common(6) for fam, c in confusions.items()},
    }
    dest = RUN / "breakdown__challenge_test.json"
    dest.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
