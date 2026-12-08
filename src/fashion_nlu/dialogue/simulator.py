"""Multi-turn dialogue simulator for the E4 context experiment.

Dialogues are built by a seeded random walk over plausible next intents. Each turn is a REAL
annotated utterance drawn from one split's pool (so test dialogues only contain test utterances),
accepted only if its GOLD frame executes successfully in the current GOLD state (e.g. "the fourth one"
needs at least four items on screen; "it" needs an item in focus). The gold outcome of every turn is
stored, so a system can be scored turn by turn.

Limitation (documented): dialogue structure comes from these hand-written transition weights, not from
real user sessions; utterances were written as single turns, not for these specific dialogues.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Optional, Sequence

from fashion_nlu.dialogue.manager import DialogueManager, DialogueState, Outcome, frame_from
from fashion_nlu.schema.records import UtteranceRecord

# Next-intent weights given what the user just did (hand-written, see limitation above).
TRANSITIONS = {
    "START": {"SEARCH_CLOTHING": 0.85, "SMALL_TALK_HELP": 0.15},
    "SMALL_TALK_HELP": {"SEARCH_CLOTHING": 1.0},
    "SEARCH_CLOTHING": {"TRY_ON_ITEM": 0.3, "SELECT_ITEM": 0.2, "COMPARE_ITEMS": 0.15, "FILTER_PRICE": 0.2, "RECOMMEND_OUTFIT": 0.05, "SEARCH_CLOTHING": 0.1},
    "FILTER_PRICE": {"TRY_ON_ITEM": 0.35, "SELECT_ITEM": 0.25, "COMPARE_ITEMS": 0.2, "FILTER_PRICE": 0.1, "SEARCH_CLOTHING": 0.1},
    "TRY_ON_ITEM": {"CHANGE_ATTRIBUTE": 0.35, "RECOMMEND_OUTFIT": 0.2, "FILTER_PRICE": 0.15, "TRY_ON_ITEM": 0.1, "SELECT_ITEM": 0.1, "SMALL_TALK_HELP": 0.1},
    "SELECT_ITEM": {"TRY_ON_ITEM": 0.4, "CHANGE_ATTRIBUTE": 0.2, "RECOMMEND_OUTFIT": 0.15, "COMPARE_ITEMS": 0.15, "FILTER_PRICE": 0.1},
    "CHANGE_ATTRIBUTE": {"TRY_ON_ITEM": 0.3, "CHANGE_ATTRIBUTE": 0.2, "RECOMMEND_OUTFIT": 0.2, "SELECT_ITEM": 0.1, "SMALL_TALK_HELP": 0.2},
    "COMPARE_ITEMS": {"SELECT_ITEM": 0.4, "TRY_ON_ITEM": 0.4, "FILTER_PRICE": 0.2},
    "RECOMMEND_OUTFIT": {"TRY_ON_ITEM": 0.4, "SELECT_ITEM": 0.3, "COMPARE_ITEMS": 0.15, "SEARCH_CLOTHING": 0.15},
}


@dataclass
class Turn:
    record: UtteranceRecord
    gold_state_before: DialogueState
    gold_outcome: Outcome
    needs_context: bool  # True if executing this turn from an EMPTY state gives a different outcome


@dataclass
class Dialogue:
    id: str
    turns: list[Turn] = field(default_factory=list)


def _acceptable(out: Outcome) -> bool:
    if out.kind == "UNRESOLVED":
        return False
    if out.kind in ("SEARCH", "FILTER") and len(out.items) < 2:
        return False
    if out.kind == "RECOMMEND" and not out.items:
        return False
    return True


def simulate(pool: Sequence[UtteranceRecord], dm: DialogueManager, n_dialogues: int, seed: int,
             min_turns: int = 4, max_turns: int = 7, prefix: str = "dlg", max_tries: int = 40) -> list[Dialogue]:
    rng = random.Random(seed)
    by_intent: dict[str, list[UtteranceRecord]] = {}
    for r in pool:
        by_intent.setdefault(r.intent, []).append(r)
    frames = {r.id: frame_from(r.intent, r.text, r.spans, gold=True) for r in pool}
    dialogues = []
    for d in range(n_dialogues):
        dlg = Dialogue(f"{prefix}-{d:04d}")
        st, prev = DialogueState(), "START"
        length = rng.randint(min_turns, max_turns)
        while len(dlg.turns) < length:
            weights = TRANSITIONS[prev]
            intent = rng.choices(list(weights), list(weights.values()))[0]
            cands = by_intent.get(intent, [])
            chosen: Optional[tuple[UtteranceRecord, Outcome, DialogueState]] = None
            used = {t.record.id for t in dlg.turns}
            for _ in range(max_tries if cands else 0):
                r = rng.choice(cands)
                if r.id in used:
                    continue
                out, new = dm.step(frames[r.id], st)
                if _acceptable(out):
                    chosen = (r, out, new)
                    break
            if chosen is None:  # this intent cannot continue from here: try another
                prev = "START" if not dlg.turns else prev
                if all(not by_intent.get(i) for i in weights):
                    break
                continue
            r, out, new = chosen
            empty_out, _ = dm.step(frames[r.id], DialogueState())
            dlg.turns.append(Turn(r, st, out, needs_context=empty_out != out))
            st, prev = new, r.intent
        dialogues.append(dlg)
    return dialogues
