"""E4 — does dialogue context help? Turn- and dialogue-level evaluation of NLU + dialogue manager.

Conditions (same NLU predictions, different use of context):
  stateless        every turn executed from an EMPTY state (a context-free NLU front-end)
  stateful         dialogue state tracker + reference resolver; turn scored from the GOLD previous
                   state ("oracle context": isolates this turn's understanding)
  stateful_chain   the system's OWN state is carried through the dialogue (errors propagate);
                   a dialogue succeeds only if every turn does
  clarify@tau      stateful + clarification policy: ask instead of acting if intent confidence < tau
                   or a reference cannot be resolved. tau is tuned on VALIDATION dialogues by
                   maximising mean utility (+1 correct action, -1 wrong action, 0 clarification).

A turn is a task success when the executed Outcome equals the gold Outcome.
"""

from __future__ import annotations

import random
from typing import Any, Optional, Sequence

import numpy as np

from fashion_nlu.dialogue.manager import DialogueManager, DialogueState, Outcome, frame_from
from fashion_nlu.dialogue.simulator import Dialogue
from fashion_nlu.models.base import Prediction

TAU_GRID = [round(x, 2) for x in np.arange(0.0, 1.0001, 0.05)]


def _pred_outcome(dm: DialogueManager, text: str, p: Prediction, st: DialogueState) -> tuple[Outcome, DialogueState]:
    return dm.step(frame_from(p.intent, text, p.spans, gold=False), st)


def turn_rows(dm: DialogueManager, dialogues: Sequence[Dialogue], preds: dict[str, Prediction]) -> list[dict[str, Any]]:
    rows = []
    for d in dialogues:
        chain_state = DialogueState()
        chain_ok = True
        for k, t in enumerate(d.turns):
            r, p = t.record, preds[t.record.id]
            gold = t.gold_outcome
            out_sf, _ = _pred_outcome(dm, r.text, p, t.gold_state_before)
            out_sl, _ = _pred_outcome(dm, r.text, p, DialogueState())
            out_ch, chain_state = _pred_outcome(dm, r.text, p, chain_state)
            chain_ok = chain_ok and out_ch == gold
            rows.append({
                "dialogue": d.id, "turn": k, "id": r.id, "text": r.text, "gold_intent": r.intent, "pred_intent": p.intent,
                "confidence": p.confidence, "needs_context": t.needs_context,
                "gold_kind": gold.kind, "pred_kind": out_sf.kind,
                "has_reference": gold.targets is not None,
                "stateful_ok": out_sf == gold, "stateless_ok": out_sl == gold, "chain_ok_turn": out_ch == gold,
                "chain_ok_prefix": chain_ok, "unresolved": out_sf.kind == "UNRESOLVED",
                "reference_ok": (out_sf.targets == gold.targets) if gold.targets is not None else None,
                "intent_ok": p.intent == r.intent,
            })
    return rows


def clarify_counts(rows: Sequence[dict[str, Any]], tau: Optional[float]) -> dict[str, float]:
    ok = wrong = ask = 0
    for x in rows:
        low = tau is not None and x["confidence"] is not None and x["confidence"] < tau
        if low or x["unresolved"]:
            ask += 1
        elif x["stateful_ok"]:
            ok += 1
        else:
            wrong += 1
    n = len(rows)
    return {"success": ok / n, "wrong_action": wrong / n, "clarification": ask / n, "utility": (ok - wrong) / n}


def tune_tau(rows: Sequence[dict[str, Any]]) -> tuple[Optional[float], list[dict[str, float]]]:
    if any(x["confidence"] is None for x in rows):
        return None, []
    curve = [{"tau": t, **clarify_counts(rows, t)} for t in TAU_GRID]
    best = max(curve, key=lambda c: (c["utility"], -c["tau"]))
    return best["tau"], curve


def summarize(rows: Sequence[dict[str, Any]], dialogues: Sequence[Dialogue], tau: Optional[float]) -> dict[str, Any]:
    def mean(key, subset=None):
        xs = [x[key] for x in (subset if subset is not None else rows) if x[key] is not None]
        return float(np.mean(xs)) if xs else None

    ctx = [x for x in rows if x["needs_context"]]
    noctx = [x for x in rows if not x["needs_context"]]
    last = {}
    for x in rows:
        last[x["dialogue"]] = x["chain_ok_prefix"]
    return {
        "n_dialogues": len(dialogues), "n_turns": len(rows), "n_context_turns": len(ctx),
        "intent_accuracy": mean("intent_ok"),
        "turn_success_stateless": mean("stateless_ok"),
        "turn_success_stateful": mean("stateful_ok"),
        "turn_success_stateful_context_turns": mean("stateful_ok", ctx),
        "turn_success_stateless_context_turns": mean("stateless_ok", ctx),
        "turn_success_stateful_no_context_turns": mean("stateful_ok", noctx),
        "reference_resolution_accuracy": mean("reference_ok"),
        "n_reference_turns": sum(x["reference_ok"] is not None for x in rows),
        "turn_success_chain": mean("chain_ok_turn"),
        "dialogue_success_chain": float(np.mean(list(last.values()))) if last else None,
        "unresolved_rate": mean("unresolved"),
        "clarify_policy": {"tau": tau, **clarify_counts(rows, tau)},
    }


def dialogue_bootstrap(rows: Sequence[dict[str, Any]], key: str, n: int = 2000, seed: int = 0,
                       subset_key: Optional[str] = None) -> tuple[float, float]:
    """Percentile CI resampling whole dialogues (turns within a dialogue are dependent)."""
    by_d: dict[str, list[dict[str, Any]]] = {}
    for x in rows:
        by_d.setdefault(x["dialogue"], []).append(x)
    keys = sorted(by_d)
    rng = random.Random(seed)
    vals = []
    for _ in range(n):
        sample = [x for _ in keys for x in by_d[keys[rng.randrange(len(keys))]]
                  if (subset_key is None or x[subset_key]) and x[key] is not None]
        if sample:
            vals.append(np.mean([x[key] for x in sample]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def paired_dialogue_bootstrap(rows: Sequence[dict[str, Any]], key_a: str, key_b: str, n: int = 2000,
                              seed: int = 0) -> tuple[float, float]:
    by_d: dict[str, list[dict[str, Any]]] = {}
    for x in rows:
        by_d.setdefault(x["dialogue"], []).append(x)
    keys = sorted(by_d)
    rng = random.Random(seed)
    vals = []
    for _ in range(n):
        sample = [x for _ in keys for x in by_d[keys[rng.randrange(len(keys))]]]
        vals.append(np.mean([x[key_a] for x in sample]) - np.mean([x[key_b] for x in sample]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)
