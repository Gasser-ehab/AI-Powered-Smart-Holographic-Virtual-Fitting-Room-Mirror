"""Evaluation metrics shared by all experiments.

Intent:   accuracy, macro/weighted precision-recall-F1, per-class report, confusion matrix,
          expected calibration error (ECE) when probabilities are available.
Slots:    entity-level micro P/R/F1 with exact (start, end, label) match — equivalent to seqeval's
          strict span matching but computed on character offsets, so it is tokenizer-independent;
          per-label P/R/F1; canonical-value accuracy on exactly matched spans.
Joint:    semantic-frame accuracy = intent correct AND predicted span set == gold span set
          (Chen et al., 2019 report the same "sentence-level semantic frame accuracy").
Statistics: percentile bootstrap CIs over utterances; exact McNemar test between two classifiers.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from typing import Any, Callable, Sequence

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from fashion_nlu.models.base import Prediction
from fashion_nlu.schema.records import UtteranceRecord


def _prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f, "support": tp + fn}


def intent_metrics(gold: Sequence[str], pred: Sequence[str], labels: Sequence[str]) -> dict[str, Any]:
    labels = list(labels)
    p, r, f, s = precision_recall_fscore_support(gold, pred, labels=labels, zero_division=0)
    mp, mr, mf, _ = precision_recall_fscore_support(gold, pred, labels=labels, average="macro", zero_division=0)
    wp, wr, wf, _ = precision_recall_fscore_support(gold, pred, labels=labels, average="weighted", zero_division=0)
    return {
        "accuracy": float(np.mean([g == q for g, q in zip(gold, pred)])),
        "macro_precision": float(mp), "macro_recall": float(mr), "macro_f1": float(mf),
        "weighted_f1": float(wf),
        "per_class": {lab: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
                      for i, lab in enumerate(labels)},
        "labels": labels,
        "confusion_matrix": confusion_matrix(gold, pred, labels=labels).tolist(),
    }


def span_sets(records: Sequence[UtteranceRecord], preds: Sequence[Prediction]):
    gold = [{(s.start, s.end, s.label) for s in r.spans} for r in records]
    pred = [{(s.start, s.end, s.label) for s in p.spans} for p in preds]
    return gold, pred


def slot_metrics(records: Sequence[UtteranceRecord], preds: Sequence[Prediction]) -> dict[str, Any]:
    gold, pred = span_sets(records, preds)
    tp = sum(len(g & p) for g, p in zip(gold, pred))
    fp = sum(len(p - g) for g, p in zip(gold, pred))
    fn = sum(len(g - p) for g, p in zip(gold, pred))
    per_label: dict[str, Counter] = {}
    for g, p in zip(gold, pred):
        for _, _, lab in g | p:
            per_label.setdefault(lab, Counter())
        for item in g & p:
            per_label[item[2]]["tp"] += 1
        for item in p - g:
            per_label[item[2]]["fp"] += 1
        for item in g - p:
            per_label[item[2]]["fn"] += 1

    # Canonical-value accuracy on exactly matched spans.
    v_ok = v_n = 0
    for rec, pr in zip(records, preds):
        gold_vals = {(s.start, s.end, s.label): s.value for s in rec.spans}
        for s in pr.spans:
            key = (s.start, s.end, s.label)
            if key in gold_vals:
                v_n += 1
                v_ok += int(s.value == gold_vals[key])
    out = _prf(tp, fp, fn)
    return {
        "micro": out,
        "per_label": {lab: _prf(c["tp"], c["fp"], c["fn"]) for lab, c in sorted(per_label.items())},
        "value_accuracy_on_matched": v_ok / v_n if v_n else None,
        "n_matched_spans": v_n,
    }


def frame_accuracy(records: Sequence[UtteranceRecord], preds: Sequence[Prediction]) -> float:
    gold, pred = span_sets(records, preds)
    return float(np.mean([r.intent == p.intent and g == q for r, p, g, q in zip(records, preds, gold, pred)]))


def expected_calibration_error(confidences: Sequence[float], correct: Sequence[bool], n_bins: int = 10) -> float:
    conf = np.asarray(confidences, dtype=float)
    corr = np.asarray(correct, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if mask.any():
            ece += mask.mean() * abs(corr[mask].mean() - conf[mask].mean())
    return float(ece)


def evaluate(records: Sequence[UtteranceRecord], preds: Sequence[Prediction], intent_labels: Sequence[str]) -> dict[str, Any]:
    if len(records) != len(preds):
        raise ValueError("records and predictions differ in length")
    gold_i = [r.intent for r in records]
    pred_i = [p.intent for p in preds]
    result = {
        "n": len(records),
        "intent": intent_metrics(gold_i, pred_i, intent_labels),
        "slots": slot_metrics(records, preds),
        "frame_accuracy": frame_accuracy(records, preds),
    }
    if all(p.intent_probs for p in preds):
        result["intent"]["ece"] = expected_calibration_error(
            [p.confidence for p in preds], [g == q for g, q in zip(gold_i, pred_i)])
    return result


# --------------------------------------------------------------------------- statistics

def bootstrap_ci(records: Sequence[UtteranceRecord], preds: Sequence[Prediction],
                 metric: Callable[[Sequence[UtteranceRecord], Sequence[Prediction]], float],
                 n_resamples: int = 1000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap CI, resampling utterances with replacement."""
    rng = random.Random(seed)
    n = len(records)
    values = []
    for _ in range(n_resamples):
        idx = [rng.randrange(n) for _ in range(n)]
        values.append(metric([records[i] for i in idx], [preds[i] for i in idx]))
    lo, hi = np.percentile(values, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def cluster_bootstrap_ci(records: Sequence[UtteranceRecord], preds: Sequence[Prediction],
                         metric: Callable[[Sequence[UtteranceRecord], Sequence[Prediction]], float],
                         groups: Sequence[str], n_resamples: int = 1000, seed: int = 0,
                         alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap that resamples whole clusters (e.g. templates / paraphrase groups).

    Utterances realised from one template share wording, so their errors are correlated; resampling
    utterances independently then gives intervals that are too narrow. Resampling clusters does not.
    """
    rng = random.Random(seed)
    members: dict[str, list[int]] = {}
    for i, g in enumerate(groups):
        members.setdefault(g, []).append(i)
    keys = sorted(members)
    values = []
    for _ in range(n_resamples):
        idx = [i for _ in keys for i in members[keys[rng.randrange(len(keys))]]]
        values.append(metric([records[i] for i in idx], [preds[i] for i in idx]))
    lo, hi = np.percentile(values, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def intent_accuracy_metric(records, preds) -> float:
    return float(np.mean([r.intent == p.intent for r, p in zip(records, preds)]))


def macro_f1_metric(labels: Sequence[str]):
    def metric(records, preds):
        return intent_metrics([r.intent for r in records], [p.intent for p in preds], labels)["macro_f1"]
    return metric


def slot_f1_metric(records, preds) -> float:
    return slot_metrics(records, preds)["micro"]["f1"]


def mcnemar_exact(correct_a: Sequence[bool], correct_b: Sequence[bool]) -> dict[str, Any]:
    """Exact two-sided McNemar (binomial) test on discordant pairs."""
    b = sum(1 for x, y in zip(correct_a, correct_b) if x and not y)
    c = sum(1 for x, y in zip(correct_a, correct_b) if y and not x)
    n = b + c
    if n == 0:
        return {"a_only_correct": b, "b_only_correct": c, "p_value": 1.0}
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return {"a_only_correct": b, "b_only_correct": c, "p_value": min(1.0, 2 * p)}
