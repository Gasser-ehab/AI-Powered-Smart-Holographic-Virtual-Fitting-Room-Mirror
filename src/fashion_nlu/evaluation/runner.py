"""Experiment runner shared by all stages: fit on train/validation, evaluate on frozen test sets.

Writes, per run:
  results.json        metrics (+ bootstrap CIs), per-slice metrics, latency, model configs, environment
  summary.csv         one row per (model, test set)
  significance.json   pairwise exact McNemar tests (intent correctness and frame correctness)
  predictions/*.jsonl every prediction, for later error analysis
  errors/*.csv        misclassified / mis-tagged utterances with a SUGGESTED error category and an
                      empty `manual_category` column that a team member must fill in
  RUN_LOG.md          appended on every run, so the number of test evaluations is on record
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import itertools
import json
import platform
import statistics
import sys
import time
from importlib import metadata
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np

from fashion_nlu.evaluation.metrics import (
    bootstrap_ci, cluster_bootstrap_ci, evaluate, frame_accuracy, intent_accuracy_metric, macro_f1_metric,
    mcnemar_exact, slot_f1_metric, span_sets,
)
from fashion_nlu.models.base import NLUModel, Prediction
from fashion_nlu.schema.records import UtteranceRecord

REFERENCE_LABELS = {"ITEM_POSITION", "ITEM_REFERENCE"}


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def environment() -> dict[str, Any]:
    pkgs = {}
    for name in ("numpy", "scikit-learn", "sklearn-crfsuite", "python-crfsuite", "pydantic", "torch", "transformers"):
        try:
            pkgs[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return {"python": sys.version.split()[0], "platform": platform.platform(), "processor": platform.processor(),
            "packages": pkgs, "timestamp": dt.datetime.now().isoformat(timespec="seconds")}


# --------------------------------------------------------------------------- errors

def suggest_error_category(rec: UtteranceRecord, pred: Prediction) -> str:
    """Heuristic first guess, to be confirmed by a human (column `manual_category`)."""
    tags = set(rec.meta.variation_tags)
    gold = {(s.start, s.end, s.label) for s in rec.spans}
    got = {(s.start, s.end, s.label) for s in pred.spans}
    if "misspelling" in tags:
        return "spelling_variation"
    if "asr_style" in tags:
        return "speech_transcription_style"
    if rec.intent != pred.intent:
        if rec.meta.ambiguous:
            return "ambiguous_language"
        if rec.context and rec.context.requires_context:
            return "context_failure"
        return "intent_confusion_unseen_wording"
    if gold != got:
        if {lab for *_, lab in gold ^ got} & REFERENCE_LABELS:
            return "reference_span_error"
        return "incorrect_slot_extraction"
    return "value_normalisation_error"


def error_rows(records: Sequence[UtteranceRecord], preds: Sequence[Prediction]) -> list[dict[str, Any]]:
    rows = []
    for rec, p in zip(records, preds):
        gold = {(s.start, s.end, s.label): s.value for s in rec.spans}
        got = {(s.start, s.end, s.label): s.value for s in p.spans}
        value_errors = [k for k in gold.keys() & got.keys() if gold[k] != got[k]]
        if rec.intent == p.intent and gold.keys() == got.keys() and not value_errors:
            continue
        fmt = lambda keys: "; ".join(f"{rec.text[s:e]}={lab}" for s, e, lab in sorted(keys))  # noqa: E731
        rows.append({
            "id": rec.id, "text": rec.text, "gold_intent": rec.intent, "pred_intent": p.intent,
            "confidence": "" if p.confidence is None else round(p.confidence, 4),
            "missed_spans": fmt(gold.keys() - got.keys()), "extra_spans": fmt(got.keys() - gold.keys()),
            "wrong_values": "; ".join(f"{rec.text[s:e]}={lab}: gold {gold[(s, e, lab)]!r} pred {got[(s, e, lab)]!r}"
                                      for s, e, lab in sorted(value_errors)),
            "variation_tags": ",".join(rec.meta.variation_tags),
            "requires_context": bool(rec.context and rec.context.requires_context),
            "suggested_category": suggest_error_category(rec, p), "manual_category": "",
        })
    return rows


# --------------------------------------------------------------------------- slices / latency

def slices(records: Sequence[UtteranceRecord]) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    for i, r in enumerate(records):
        keys = [f"tag:{t}" for t in r.meta.variation_tags] or ["tag:none"]
        keys.append("context:required" if r.context and r.context.requires_context else "context:none")
        keys.append(f"source:{r.meta.source.value if hasattr(r.meta.source, 'value') else r.meta.source}")
        for k in keys:
            out.setdefault(k, []).append(i)
    return dict(sorted(out.items()))


def slice_metrics(records, preds, labels) -> dict[str, Any]:
    res = {}
    for name, idx in slices(records).items():
        rs, ps = [records[i] for i in idx], [preds[i] for i in idx]
        m = evaluate(rs, ps, labels)
        res[name] = {"n": len(idx), "intent_accuracy": m["intent"]["accuracy"],
                     "slot_f1": m["slots"]["micro"]["f1"], "frame_accuracy": m["frame_accuracy"]}
    return res


def latency_ms(model: NLUModel, texts: Sequence[str], warmup: int = 20) -> dict[str, float]:
    """Batch-size-1 wall-clock latency per utterance (what an interactive system sees)."""
    for t in list(texts)[:warmup]:
        model.predict([t])
    times = []
    for t in texts:
        t0 = time.perf_counter()
        model.predict([t])
        times.append((time.perf_counter() - t0) * 1000)
    return {"median": statistics.median(times), "p95": float(np.percentile(times, 95)),
            "mean": statistics.fmean(times), "n": len(times)}


# --------------------------------------------------------------------------- main entry

def prediction_json(rec: UtteranceRecord, p: Prediction) -> dict[str, Any]:
    return {"id": rec.id, "text": rec.text, "gold_intent": rec.intent, "pred_intent": p.intent,
            "intent_probs": p.intent_probs,
            "pred_spans": [{"start": s.start, "end": s.end, "label": s.label, "value": s.value,
                            "text": rec.text[s.start:s.end]} for s in p.spans]}


def run_experiment(name: str, factories: dict[str, Callable[[], NLUModel]], train, validation,
                   test_sets: dict[str, Sequence[UtteranceRecord]], intent_labels: Sequence[str], out_dir: Path,
                   data_files: dict[str, Path], seed: int, n_resamples: int = 1000, warmup: int = 20,
                   after_fit: Optional[Callable[[str, NLUModel, dict[str, Any]], None]] = None) -> dict[str, Any]:
    out_dir = Path(out_dir)
    (out_dir / "predictions").mkdir(parents=True, exist_ok=True)
    (out_dir / "errors").mkdir(parents=True, exist_ok=True)
    labels = list(intent_labels)
    results: dict[str, Any] = {
        "experiment": name, "seed": seed, "environment": environment(),
        "data": {k: {"path": str(v), "sha256": sha256(v)} for k, v in data_files.items()},
        "intent_labels": labels, "models": {},
    }
    summary, correct = [], {}
    for model_name, factory in factories.items():
        print(f"[{model_name}] fitting on train ({len(train)}) / tuning on validation ({len(validation)})", flush=True)
        t0 = time.perf_counter()
        model = factory().fit(train, validation)
        fit_s = time.perf_counter() - t0
        entry: dict[str, Any] = {"config": model.config(), "fit_seconds": fit_s}
        val_preds = model.predict([r.text for r in validation])
        entry["validation"] = evaluate(validation, val_preds, labels)
        if after_fit is not None:  # e.g. keep a model chosen on VALIDATION for the API stage
            after_fit(model_name, model, entry["validation"])
        entry["test"] = {}
        for ts_name, recs in test_sets.items():
            preds = model.predict([r.text for r in recs])
            m = evaluate(recs, preds, labels)
            ci = {
                "intent_accuracy": bootstrap_ci(recs, preds, intent_accuracy_metric, n_resamples, seed),
                "intent_macro_f1": bootstrap_ci(recs, preds, macro_f1_metric(labels), n_resamples, seed),
                "slot_f1": bootstrap_ci(recs, preds, slot_f1_metric, n_resamples, seed),
                "frame_accuracy": bootstrap_ci(recs, preds, frame_accuracy, n_resamples, seed),
            }
            m["ci95"] = ci
            # Template-level (cluster) CIs: utterances from one template have correlated errors.
            groups = [r.meta.paraphrase_group or r.id for r in recs]
            m["ci95_template_cluster"] = {
                "intent_accuracy": cluster_bootstrap_ci(recs, preds, intent_accuracy_metric, groups, n_resamples, seed),
                "intent_macro_f1": cluster_bootstrap_ci(recs, preds, macro_f1_metric(labels), groups, n_resamples, seed),
                "slot_f1": cluster_bootstrap_ci(recs, preds, slot_f1_metric, groups, n_resamples, seed),
                "frame_accuracy": cluster_bootstrap_ci(recs, preds, frame_accuracy, groups, n_resamples, seed),
                "n_clusters": len(set(groups)),
            }
            m["slices"] = slice_metrics(recs, preds, labels)
            m["latency_ms"] = latency_ms(model, [r.text for r in recs], warmup)
            entry["test"][ts_name] = m
            gold_s, pred_s = span_sets(recs, preds)
            correct[(model_name, ts_name)] = {
                "intent": [r.intent == p.intent for r, p in zip(recs, preds)],
                "frame": [r.intent == p.intent and g == q for r, p, g, q in zip(recs, preds, gold_s, pred_s)],
            }
            with open(out_dir / "predictions" / f"{model_name}__{ts_name}.jsonl", "w", encoding="utf-8") as f:
                for r, p in zip(recs, preds):
                    f.write(json.dumps(prediction_json(r, p), ensure_ascii=False) + "\n")
            rows = error_rows(recs, preds)
            with open(out_dir / "errors" / f"{model_name}__{ts_name}.csv", "w", encoding="utf-8", newline="") as f:
                fields = ["id", "text", "gold_intent", "pred_intent", "confidence", "missed_spans", "extra_spans",
                          "wrong_values", "variation_tags", "requires_context", "suggested_category", "manual_category"]
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                w.writerows(rows)
            summary.append({
                "model": model_name, "test_set": ts_name, "n": m["n"],
                "intent_accuracy": m["intent"]["accuracy"], "intent_accuracy_ci": ci["intent_accuracy"],
                "intent_macro_f1": m["intent"]["macro_f1"], "intent_macro_f1_ci": ci["intent_macro_f1"],
                "slot_precision": m["slots"]["micro"]["precision"], "slot_recall": m["slots"]["micro"]["recall"],
                "slot_f1": m["slots"]["micro"]["f1"], "slot_f1_ci": ci["slot_f1"],
                "value_accuracy": m["slots"]["value_accuracy_on_matched"],
                "frame_accuracy": m["frame_accuracy"], "frame_accuracy_ci": ci["frame_accuracy"],
                "ece": m["intent"].get("ece"), "latency_median_ms": m["latency_ms"]["median"],
                "latency_p95_ms": m["latency_ms"]["p95"], "errors": len(rows),
            })
            print(f"  {ts_name}: acc={m['intent']['accuracy']:.3f} macroF1={m['intent']['macro_f1']:.3f} "
                  f"slotF1={m['slots']['micro']['f1']:.3f} frame={m['frame_accuracy']:.3f}", flush=True)
        results["models"][model_name] = entry
        del model  # free GPU memory before the next model

    sig = {}
    for ts_name in test_sets:
        for a, b in itertools.combinations(factories, 2):
            sig[f"{a} vs {b} | {ts_name}"] = {
                k: mcnemar_exact(correct[(a, ts_name)][k], correct[(b, ts_name)][k]) for k in ("intent", "frame")}
    results["significance"] = sig

    (out_dir / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "significance.json").write_text(json.dumps(sig, indent=2), encoding="utf-8")
    with open(out_dir / "summary.csv", "w", encoding="utf-8", newline="") as f:
        fmt = lambda v: f"{v[0]:.4f}-{v[1]:.4f}" if isinstance(v, tuple) else (f"{v:.4f}" if isinstance(v, float) else v)  # noqa: E731
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows([{k: fmt(v) for k, v in row.items()} for row in summary])
    with open(out_dir / "RUN_LOG.md", "a", encoding="utf-8") as f:
        f.write(f"- {results['environment']['timestamp']}: `{name}` evaluated {list(factories)} on {list(test_sets)}\n")
    return results
