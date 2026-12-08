r"""Seed-aware post-hoc statistics for a finished run, from its saved predictions (no model is re-run).

Models named `<family>_s<k>` are seeds of one family. For every family:
  * per-seed point estimates, their mean and standard deviation;
  * a template-level (cluster) bootstrap CI of the SEED-AVERAGED metric: in each resample the same
    templates are drawn, the metric is computed for every seed and averaged, so the interval covers
    both template sampling and seed variance (in the averaged sense);
  * paired template-level CIs for the difference between two families' seed-averaged metrics.

    .venv\Scripts\python experiments\analyze_run.py results\stage4\synthetic_v1 data\splits\synthetic_v1\test.jsonl synthetic_test
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from fashion_nlu.data.io import read_records
from fashion_nlu.evaluation.metrics import (
    evaluate, frame_accuracy, intent_accuracy_metric, macro_f1_metric, slot_f1_metric,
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


def family_of(model: str) -> str:
    m = re.fullmatch(r"(.+)_s\d+", model)
    return m.group(1) if m else model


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

    families: dict[str, list[list[Prediction]]] = defaultdict(list)
    members_of: dict[str, list[str]] = defaultdict(list)
    for f in sorted((args.run_dir / "predictions").glob(f"*__{args.test_name}.jsonl")):
        model = f.name.split("__")[0]
        by_id = load_preds(f)
        families[family_of(model)].append([by_id[r.id] for r in recs])
        members_of[family_of(model)].append(model)

    def fam_metric(fam: str, f, idx=None) -> float:
        rs = recs if idx is None else [recs[i] for i in idx]
        vals = [f(rs, seed_preds if idx is None else [seed_preds[i] for i in idx]) for seed_preds in families[fam]]
        return float(np.mean(vals))

    members: dict[str, list[int]] = {}
    for i, g in enumerate(groups):
        members.setdefault(g, []).append(i)
    keys = sorted(members)
    rng = random.Random(args.seed)
    draws = [[i for _ in keys for i in members[keys[rng.randrange(len(keys))]]] for _ in range(args.resamples)]

    out = {"test_set": args.test_name, "n_utterances": len(recs), "n_templates": len(keys),
           "resamples": args.resamples, "seed": args.seed, "families": {}, "paired_differences": {}}
    boot: dict[tuple[str, str], np.ndarray] = {}
    for fam in families:
        entry = {"members": members_of[fam], "n_seeds": len(families[fam])}
        for k, f in metrics.items():
            per_seed = [f(recs, sp) for sp in families[fam]]
            boot[(fam, k)] = np.array([fam_metric(fam, f, idx) for idx in draws])
            lo, hi = np.percentile(boot[(fam, k)], [2.5, 97.5])
            entry[k] = {"mean": float(np.mean(per_seed)), "std": float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else 0.0,
                        "per_seed": per_seed, "ci95_template_cluster": [float(lo), float(hi)]}
        # ECE (if probabilities) and slot value accuracy, mean over seeds
        evals = [evaluate(recs, sp, labels) for sp in families[fam]]
        eces = [e["intent"].get("ece") for e in evals]
        entry["ece_mean"] = float(np.mean(eces)) if all(x is not None for x in eces) else None
        entry["value_accuracy_mean"] = float(np.mean([e["slots"]["value_accuracy_on_matched"] for e in evals]))
        out["families"][fam] = entry
        print(fam, {k: (round(entry[k]["mean"], 3), round(entry[k]["std"], 3),
                        tuple(round(x, 3) for x in entry[k]["ci95_template_cluster"])) for k in metrics}, flush=True)

    for a, b in itertools.combinations(families, 2):
        res = {}
        for k in metrics:
            diff = boot[(a, k)] - boot[(b, k)]
            lo, hi = np.percentile(diff, [2.5, 97.5])
            res[k] = {"point": out["families"][a][k]["mean"] - out["families"][b][k]["mean"],
                      "ci95": [float(lo), float(hi)], "excludes_zero": bool(lo > 0 or hi < 0)}
        out["paired_differences"][f"{a} - {b}"] = res
        print(f"{a} - {b}:", {k: (round(v["point"], 3), [round(x, 3) for x in v["ci95"]]) for k, v in res.items()})
    dest = args.run_dir / f"family_stats__{args.test_name}.json"
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("->", dest)


if __name__ == "__main__":
    main()
