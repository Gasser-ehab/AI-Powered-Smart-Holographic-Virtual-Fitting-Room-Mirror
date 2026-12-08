"""Framework-independent service layer behind the HTTP API (testable without FastAPI).

  understand(text)              -> NLUResult (stateless; the contract of POST /nlp/understand)
  turn(session_id, text)        -> NLU + dialogue state update + resolved action + system reply
  undo(session_id)              -> restore the state before the last turn (user correction)

Privacy: sessions live in memory only, hold item IDs and the dialogue state — no audio, images or
personal data — and are dropped on reset or server restart.
"""

from __future__ import annotations

import os
from dataclasses import asdict
from pathlib import Path
from typing import Any, Optional

from fashion_nlu.dialogue.catalog import Item, generate_catalog, load_catalog
from fashion_nlu.dialogue.manager import DialogueManager, DialogueState, Outcome, frame_from
from fashion_nlu.models.base import NLUModel, Prediction
from fashion_nlu.paths import PROJECT_ROOT
from fashion_nlu.preprocessing.normalize import normalize_text
from fashion_nlu.schema.ontology import get_default_ontology
from fashion_nlu.schema.records import IntentScore, NLUResult, SlotPrediction

TRY_ON_NOTICE = ("This is a virtual preview only. It does not guarantee fit or show exact measurements; "
                 "please check the size guide.")
DEFAULT_TAU = 0.0  # E4: a confidence threshold did not improve utility on validation dialogues


def load_model(kind: Optional[str] = None) -> NLUModel:
    """FASHION_NLU_MODEL = 'rules' | 'transformer' | path to a saved transformer. Default: transformer if saved."""
    kind = kind or os.environ.get("FASHION_NLU_MODEL", "auto")
    tdir = PROJECT_ROOT / "artifacts" / "nlu" / "E3a_distilbert"
    if kind not in ("rules", "auto", "transformer"):
        tdir, kind = Path(kind), "transformer"
    if kind in ("auto", "transformer") and (tdir / "joint_model.pt").exists():
        from fashion_nlu.models.joint_transformer import JointTransformerNLU
        return JointTransformerNLU.load(tdir)
    if kind == "transformer":
        raise FileNotFoundError(f"no saved transformer in {tdir}")
    from fashion_nlu.models.rules import RuleBasedNLU
    return RuleBasedNLU()


class FashionAssistant:
    def __init__(self, model: Optional[NLUModel] = None, catalog: Optional[list[Item]] = None, tau: float = DEFAULT_TAU) -> None:
        self.model = model or load_model()
        path = PROJECT_ROOT / "data" / "catalog" / "catalog_v1.json"
        self.dm = DialogueManager(catalog or (load_catalog(path) if path.exists() else generate_catalog()))
        self.tau = tau
        self.ontology = get_default_ontology()
        self.sessions: dict[str, list[DialogueState]] = {}  # stack of states: undo pops

    # ------------------------------------------------------------------ stateless NLU
    def _predict(self, text: str) -> Prediction:
        return self.model.predict([text])[0]

    def understand(self, text: str) -> NLUResult:
        p = self._predict(text)
        conf = p.confidence
        top = sorted((p.intent_probs or {p.intent: 1.0}).items(), key=lambda kv: -kv[1])[:3]
        low = conf is not None and conf < self.tau
        return NLUResult(
            text=text, normalized_text=normalize_text(text).text, intent=p.intent,
            confidence=conf if conf is not None else 1.0,
            intent_top_k=[IntentScore(intent=i, probability=float(v)) for i, v in top],
            slots=[SlotPrediction(label=s.label, text=text[s.start:s.end], start=s.start, end=s.end,
                                  value=s.value, role=s.role) for s in p.spans],
            needs_clarification=low, clarification_reason="low_confidence" if low else None,
            model_name=getattr(self.model, "name", type(self.model).__name__),
            ontology_version=self.ontology.version,
        )

    # ------------------------------------------------------------------ dialogue
    def state(self, session_id: str) -> DialogueState:
        return self.sessions.setdefault(session_id, [DialogueState()])[-1]

    def turn(self, session_id: str, text: str) -> dict[str, Any]:
        nlu = self.understand(text)
        p = self._predict(text)
        st = self.state(session_id)
        if nlu.needs_clarification:
            out, new = Outcome("CLARIFY"), st
        else:
            out, new = self.dm.step(frame_from(p.intent, text, p.spans, gold=False), st)
        if out.kind not in ("UNRESOLVED", "CLARIFY", "RESPOND"):
            self.sessions[session_id].append(new)
        return {"nlu": nlu.model_dump(mode="json"), "action": {"kind": out.kind, "items": list(out.items),
                "extra": list(out.extra)}, "reply": self.reply(out, nlu), "items": [asdict(self.dm.by_id[i]) for i in out.items
                                                                                    if i in self.dm.by_id],
                "state": asdict(self.state(session_id)), "notice": TRY_ON_NOTICE if out.kind == "TRY_ON" else None}

    def undo(self, session_id: str) -> dict[str, Any]:
        stack = self.sessions.setdefault(session_id, [DialogueState()])
        if len(stack) > 1:
            stack.pop()
        return {"state": asdict(stack[-1]), "reply": "Okay, I undid the last step."}

    def reset(self, session_id: str) -> None:
        self.sessions.pop(session_id, None)

    # ------------------------------------------------------------------ response generation (templates)
    def _name(self, item_id: str) -> str:
        it = self.dm.by_id.get(item_id)
        return f"{it.color} {it.style} {it.material} {it.category} ({it.price:.0f} EGP)" if it else item_id

    def reply(self, out: Outcome, nlu: NLUResult) -> str:
        k, items = out.kind, out.items
        if k in ("SEARCH", "FILTER"):
            if not items:
                return "I couldn't find anything matching that. Want to try a different color or price?"
            listing = "; ".join(f"{n}. {self._name(i)}" for n, i in enumerate(items, 1))
            return f"Here {'is what I found' if k == 'SEARCH' else 'are the updated results'}: {listing}."
        if k == "TRY_ON":
            return f"Showing the {self._name(items[0])} on your preview. {TRY_ON_NOTICE}"
        if k == "SELECT":
            return f"Selected the {self._name(items[0])}. Would you like to try it on?"
        if k == "MODIFY":
            size = f" in size {out.extra[0]}" if out.extra else ""
            return f"Here is the {self._name(items[0])}{size}."
        if k == "COMPARE":
            return "Comparing: " + " vs. ".join(self._name(i) for i in items) + "."
        if k == "RECOMMEND":
            return ("These would go well together: " + "; ".join(self._name(i) for i in items) + ".") if items else \
                "I couldn't put together a matching outfit from the current catalog."
        if k == "CLARIFY":
            return "Sorry, I'm not sure what you meant. Could you rephrase, or tap an item on the screen?"
        if k == "UNRESOLVED":
            return {"TRY_ON": "Which item would you like to try on? You can say 'the second one'.",
                    "SELECT": "Which item do you mean?", "MODIFY": "Which item should I change, and how?",
                    "COMPARE": "Which two items should I compare?", "FILTER": "Cheaper than which item?",
                    "RECOMMEND": "What should the outfit go with?"}.get(out.extra[0] if out.extra else "",
                                                                          "Could you tell me which item you mean?")
        return ("Hi! I can search clothes, filter by price, show you items on your preview, change colors or sizes, "
                "compare items and suggest outfits. Try: 'show me black shirts under 800 pounds'.")
