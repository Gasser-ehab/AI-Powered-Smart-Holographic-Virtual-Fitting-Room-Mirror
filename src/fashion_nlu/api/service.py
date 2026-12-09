"""Framework-independent service layer behind the HTTP API (testable without FastAPI).

  understand(text)              -> NLUResult (stateless; the contract of POST /nlp/understand)
  turn(session_id, text)        -> NLU + dialogue state update + resolved action + system reply
  undo(session_id)              -> restore the state before the last turn (user correction)

Privacy: sessions live in memory only, hold item IDs and the dialogue state — no audio, images or
personal data — and are dropped on reset or server restart.
"""

from __future__ import annotations

import os
import re
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Optional

from fashion_nlu.dialogue.catalog import Item, generate_catalog, load_catalog
from fashion_nlu.dialogue.manager import N_RESULTS, DialogueManager, DialogueState, Outcome, frame_from
from fashion_nlu.models.base import NLUModel, Prediction
from fashion_nlu.paths import PROJECT_ROOT
from fashion_nlu.preprocessing.normalize import normalize_text
from fashion_nlu.schema.ontology import get_default_ontology
from fashion_nlu.schema.records import IntentScore, NLUResult, SlotPrediction

TRY_ON_NOTICE = ("This is a virtual preview only. It does not guarantee fit or show exact measurements; "
                 "please check the size guide.")
DEFAULT_TAU = 0.0  # E4: a confidence threshold did not improve utility on validation dialogues
ITEM_ATTRS = {"COLOR", "STYLE", "MATERIAL", "PATTERN"}  # slots that describe one garment
REFERENCES = {"ITEM_POSITION", "ITEM_REFERENCE"}
_JOIN = re.compile(r"\b(?:and|plus|with|or)\b|[,&+]", re.I)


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
        wanted: dict[str, Any] = {}
        # Clothing words the catalogue does not know ("sweatpants") have no canonical value. The executor would
        # silently ignore them and show something else, so say so instead (demo layer; the executor is unchanged).
        unknown = [text[s.start:s.end] for s in p.spans if s.label == "CATEGORY" and s.value is None]
        known = [s for s in p.spans if s.label == "CATEGORY" and s.value is not None]
        has_ref = any(s.label in REFERENCES for s in p.spans)
        outfit: list[tuple[str, dict[str, Any]]] = []
        if nlu.needs_clarification:
            out, new = Outcome("CLARIFY"), st
        elif unknown and not known and not has_ref and p.intent in ("SEARCH_CLOTHING", "TRY_ON_ITEM"):
            out, new = Outcome("NOT_IN_CATALOG", extra=tuple(unknown)), st
        elif p.intent == "TRY_ON_ITEM" and known and len(known) + len(unknown) >= 2 and not has_ref:
            out, new, outfit = self._try_outfit(p, text, st)  # "try on black jeans and a white shirt"
        else:
            spans = [s for s in p.spans if not (s.label == "CATEGORY" and s.value is None)]
            frame = frame_from(p.intent, text, spans, gold=False)
            out, new = self.dm.step(frame, st)
            if out.kind == "SEARCH" and len(known) >= 2 and not has_ref:  # "black jeans and white shirts"
                out, new = self._search_each(p, text, out, new)
            # What the user asked for: this turn's frame for a change, the accumulated search for a listing.
            wanted = dict(new.search) if out.kind in ("SEARCH", "FILTER") else dict(frame.constraints)
        if out.kind not in ("UNRESOLVED", "CLARIFY", "RESPOND", "NOT_IN_CATALOG"):
            self.sessions[session_id].append(new)
        if outfit:
            reply = self._outfit_reply(outfit, unknown)
        else:
            reply = self.reply(out, nlu, wanted if out.kind in ("SEARCH", "FILTER", "MODIFY", "TRY_ON") else None)
            if unknown and out.kind not in ("NOT_IN_CATALOG", "CLARIFY"):
                reply = f"I don't have {self._join(unknown)} in the catalogue. " + reply
        cur = self.state(session_id)
        active = self.dm.by_id.get(cur.active_item) if cur.active_item else None
        return {"nlu": nlu.model_dump(mode="json"), "action": {"kind": out.kind, "items": list(out.items),
                "extra": list(out.extra)}, "reply": reply, "items": [asdict(self.dm.by_id[i]) for i in out.items
                                                                                    if i in self.dm.by_id],
                "state": asdict(cur), "active_item": asdict(active) if active else None,
                "notice": TRY_ON_NOTICE if out.kind in ("TRY_ON", "MODIFY") else None}

    @staticmethod
    def _split_items(p: Prediction, text: str) -> tuple[list[list[Any]], list[Any]]:
        """Split a request that names several garments into one span group per known garment.

        Each colour/style/material/pattern belongs to the garment it is next to: the one after it ("black jeans")
        unless it follows a garment with no 'and'/','/'with' in between ("jeans in black"). A trailing description
        goes to the last garment ("a shirt and jeans in black"). Descriptions of a garment the catalogue does not
        know are dropped with it. Other slots (price, size, ...) are shared by all garments."""
        groups: list[list[Any]] = []
        shared: list[Any] = []
        pending: list[Any] = []
        current: Optional[list[Any]] = None
        for s in sorted(p.spans, key=lambda s: s.start):
            if s.label == "CATEGORY":
                current = [s] + pending
                pending = []
                if s.value is not None:  # unknown garments are reported in the reply, not searched
                    groups.append(current)
            elif s.label in ITEM_ATTRS:
                if current is not None and not _JOIN.search(text[current[0].end:s.start]):
                    current.append(s)
                else:
                    pending.append(s)
            else:
                shared.append(s)
        if pending and current is not None and current[0].value is not None:
            current.extend(pending)
        return groups, shared

    def _search_each(self, p: Prediction, text: str, out: Outcome, new: DialogueState):
        """List results for each named garment in turn (the executor ranks all colours against all categories,
        so "black jeans and white shirts" could list only shirts). The stored search constraints are unchanged."""
        groups, shared = self._split_items(p, text)
        lists = [self.dm.search(frame_from("SEARCH_CLOTHING", text, g + shared, gold=False).constraints) for g in groups]
        merged: list[str] = []
        for rank in range(N_RESULTS):
            for lst in lists:
                if rank < len(lst) and lst[rank] not in merged and len(merged) < N_RESULTS:
                    merged.append(lst[rank])
        if not merged:
            return out, new
        return Outcome("SEARCH", tuple(merged)), replace(new, last_results=tuple(merged))

    def _try_outfit(self, p: Prediction, text: str, st: DialogueState):
        """Several garments in one try-on request: each one is looked up like a single try-on (see _split_items)."""
        groups, shared = self._split_items(p, text)
        items: list[str] = []
        done: list[tuple[str, dict[str, Any]]] = []
        for g in groups:
            frame = frame_from("TRY_ON_ITEM", text, g + shared, gold=False)
            out, nxt = self.dm.step(frame, st)
            if out.kind == "TRY_ON" and out.items and out.items[0] not in items:
                st = nxt
                items.append(out.items[0])
                done.append((out.items[0], dict(frame.constraints)))
        if not items:
            return Outcome("UNRESOLVED", extra=("TRY_ON",)), st, []
        return Outcome("TRY_ON", tuple(items), targets=tuple(items)), st, done

    @staticmethod
    def _join(words: list[str]) -> str:
        return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " or " + words[-1]

    def _outfit_reply(self, done: list[tuple[str, dict[str, Any]]], unknown: list[str]) -> str:
        parts = []
        for item_id, wanted in done:
            missing = self._unmet(item_id, wanted)
            cat = self.dm.by_id[item_id].category
            parts.append(f"the {self._name(item_id)}" + (f" (I have no {' '.join(missing)} {cat}; this is the closest)"
                                                        if missing else ""))
        names = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
        lead = f"I don't have {self._join(unknown)} in the catalogue. " if unknown else ""
        return f"{lead}Showing {names} on your preview. {TRY_ON_NOTICE}"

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
        if not it:
            return item_id
        pattern = "" if it.pattern == "plain" else f"{it.pattern} "
        return f"{it.color} {it.style} {it.material} {pattern}{it.category} ({it.price:.0f} EGP)"

    # Attributes that only rank results (category and price are hard filters in DialogueManager.search).
    SOFT_ATTRS = ("color", "style", "material", "pattern")

    def _unmet(self, item_id: str, wanted: dict[str, Any]) -> list[str]:
        """Requested soft attribute values this item does not have (relative values like 'darker' are skipped)."""
        it = self.dm.by_id.get(item_id)
        missing = []
        for key in self.SOFT_ATTRS:
            val = wanted.get(key)
            if it is None or val is None:
                continue
            vals = val if isinstance(val, list) else [val]
            if any(v in ("darker", "lighter") for v in vals):
                continue
            if it.attr(key) not in vals:
                missing.append(" or ".join(str(v) for v in vals))
        return missing

    def reply(self, out: Outcome, nlu: NLUResult, wanted: Optional[dict[str, Any]] = None) -> str:
        """Template reply. `wanted` (the requested constraints) lets the reply say honestly when the catalog has
        no exact match: search ranks by colour/style/material/pattern instead of filtering, and a change request
        returns the closest item."""
        k, items, wanted = out.kind, out.items, wanted or {}
        if k in ("SEARCH", "FILTER"):
            if not items:
                return "I couldn't find anything matching that. Want to try a different color or price?"
            listing = "; ".join(f"{n}. {self._name(i)}" for n, i in enumerate(items, 1))
            exact = sum(not self._unmet(i, wanted) for i in items)
            if exact == len(items):
                return f"Here {'is what I found' if k == 'SEARCH' else 'are the updated results'}: {listing}."
            if exact == 0:
                return f"I couldn't find an exact match, so here are the closest items: {listing}."
            return (f"{exact} of these match{'es' if exact == 1 else ''} exactly; the rest are similar "
                    f"items: {listing}.")
        if k == "TRY_ON":
            missing = self._unmet(items[0], wanted)
            if missing:
                cat = self.dm.by_id[items[0]].category
                return (f"I don't have a {' '.join(missing)} {cat}, so here is the closest: the "
                        f"{self._name(items[0])}. {TRY_ON_NOTICE}")
            return f"Showing the {self._name(items[0])} on your preview. {TRY_ON_NOTICE}"
        if k == "NOT_IN_CATALOG":
            cats = sorted({it.category for it in self.dm.items})
            return (f"Sorry, I don't have {self._join(list(out.extra))} in the catalogue. I have: "
                    f"{', '.join(cats)}.")
        if k == "SELECT":
            return f"Selected the {self._name(items[0])}. Would you like to try it on?"
        if k == "MODIFY":
            size = f" in size {out.extra[0]}" if out.extra and wanted.get("size") is not None else ""
            missing = self._unmet(items[0], wanted)
            if missing:
                cur = self.dm.by_id[items[0]]
                alts = sorted((it for it in self.dm.items if it.category == cur.category
                               and not self._unmet(it.id, wanted)), key=lambda it: abs(it.price - cur.price))
                ask = ", ".join(missing)
                if alts:
                    return (f"This {cur.category} isn't available in {ask}, so I kept the {self._name(items[0])}"
                            f"{size}. I do have a {self._name(alts[0].id)}: say 'show me {ask} {cur.category}s' "
                            f"to see the options.")
                return (f"Sorry, I don't have any {cur.category} in {ask}. The closest I have is the "
                        f"{self._name(items[0])}{size}.")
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
