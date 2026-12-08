r"""Post-hoc statistics for a finished run, computed from its saved predictions (no model is re-run).

Adds template-level (cluster) bootstrap CIs and paired template-level CIs for differences between
models. Needed because the split is grouped by template: errors are correlated within a template,
so utterance-level CIs and McNemar p-values overstate certainty.

    .venv\Scripts\python experiments\analyze_baselines.py results\baselines\synthetic_v1 data\splits\synthetic_v1\test.jsonl synthetic_test
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
from pathlib import Path

import numpy as np

from fashion_nlu.data.io import read_records
from fashion_nlu.evaluation.metrics import (
    cluster_bootstrap_ci, frame_accuracy, intent_accuracy_metric, macro_f1_metric, slot_f1_metric,
)
from fashion_nlu.models.base import PredSpan, Prediction
from fashion_nlu.schema.ontology import get_default_ontology


def load_preds(path: Path) -> dict[str, Prediction]:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        d = json.loads(line)
        out[d["id"]] = Prediction(d["pred_intent"], [PredSpan(s["start"], s["end"], s["label"], s["value"])
                                                     for s in d["pred_spans"]], d["intent_probs"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("test_file", type=Path)
    ap.add_argument("test_name")
    ap.add_argument("--resamples", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261208)
    args = ap.parse_args()
    recs = read_records(args.test_file)
    groups = [r.meta.paraphrase_group or r.id for r in recs]
    labels = get_default_ontology().intent_names
    metrics = {"intent_accuracy": intent_accuracy_metric, "intent_macro_f1": macro_f1_metric(labels),
               "slot_f1": slot_f1_metric, "frame_accuracy": frame_accuracy}
    models = sorted(p.name.split("__")[0] for p in (args.run_dir / "predictions").glob(f"*__{args.test_name}.jsonl"))
    preds = {}
    for m in models:
        by_id = load_preds(args.run_dir / "predictions" / f"{m}__{args.test_name}.jsonl")
        preds[m] = [by_id[r.id] for r in recs]

    out = {"test_set": args.test_name, "n_utterances": len(recs), "n_templates": len(set(groups)),
           "resamples": args.resamples, "seed": args.seed, "models": {}, "paired_differences": {}}
    for m in models:
        out["models"][m] = {k: {"point": f(recs, preds[m]),
                                "ci95_template_cluster": cluster_bootstrap_ci(recs, preds[m], f, groups, args.resamples, args.seed)}
                            for k, f in metrics.items()}

    # Paired cluster bootstrap of A - B: the same resampled templates are used for both models.
    members: dict[str, list[int]] = {}
    for i, g in enumerate(groups):
        members.setdefault(g, []).append(i)
    keys = sorted(members)
    rng = random.Random(args.seed)
    draws = [[i for _ in keys for i in members[keys[rng.randrange(len(keys))]]] for _ in range(args.resamples)]
    for a, b in itertools.combinations(models, 2):
        res = {}
        for k, f in metrics.items():
            diffs = [f([recs[i] for i in idx], [preds[a][i] for i in idx]) - f([recs[i] for i in idx], [preds[b][i] for i in idx])
                     for idx in draws]
            lo, hi = np.percentile(diffs, [2.5, 97.5])
            res[k] = {"point": f(recs, preds[a]) - f(recs, preds[b]), "ci95": [float(lo), float(hi)],
                      "excludes_zero": bool(lo > 0 or hi < 0)}
        out["paired_differences"][f"{a} - {b}"] = res
    dest = args.run_dir / f"template_cluster_stats__{args.test_name}.json"
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: {m: [round(v["point"], 3), [round(x, 3) for x in v["ci95"]], v["excludes_zero"]]
                          for m, v in d.items()} for k, d in out["paired_differences"].items()}, indent=1))
    for m, d in out["models"].items():
        print(m, {k: (round(v["point"], 3), tuple(round(x, 3) for x in v["ci95_template_cluster"])) for k, v in d.items()})


if __name__ == "__main__":
    main()
