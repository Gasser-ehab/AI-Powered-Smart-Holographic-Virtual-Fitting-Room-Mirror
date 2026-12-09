"""Dialogue state tracking, reference resolution and action execution (Stage 5).

Pipeline per turn:  NLU (intent + spans) -> roles -> symbolic ActionFrame (schema/actions.py)
                    -> resolve targets against the DialogueState -> execute on the catalog
                    -> Outcome (canonical, comparable) + new DialogueState.

The same deterministic executor runs on GOLD frames and on PREDICTED frames, so a turn is a task
success exactly when both produce the same Outcome (same results shown, same item tried on, ...).

State (what the system remembers):
  last_results     items currently displayed, in order (targets of "the second one", "them")
  active_item      item in focus (tried on / selected / modified) — target of "it", "this one"
  history          items tried on / focused, in order — target of "the previous one"
  compared         items of the last comparison — helps "the other one"
  search           constraints of the last search — refined by price filters
  size             size currently requested (default M)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from typing import Any, Optional, Sequence

from fashion_nlu.dialogue.catalog import ACCESSORIES, BOTTOMS, FULL, OUTER, SHOES, SIZES, TOPS, Item
from fashion_nlu.schema.actions import build_expected_action
from fashion_nlu.schema.records import ActionFrame, ActionType, ItemRef

N_RESULTS = 5
N_RECOMMEND = 3
FX_TO_EGP = {"EGP": 1.0, "USD": 50.0, "EUR": 55.0}  # fixed synthetic rates (documented, not live rates)
ATTRS = ("category", "color", "style", "material", "pattern")
DARKER = {"white": "grey", "grey": "black", "beige": "brown", "pink": "red", "blue": "navy", "yellow": "orange",
          "green": "navy", "red": "brown", "purple": "navy", "orange": "brown", "brown": "black", "navy": "black"}
LIGHTER = {"black": "grey", "grey": "white", "navy": "blue", "brown": "beige", "red": "pink", "blue": "white",
           "green": "yellow", "purple": "pink", "orange": "yellow", "beige": "white", "pink": "white"}
NEUTRAL = {"black", "white", "grey", "beige", "navy"}
COMPLEMENT = {**{c: ["trousers", "jeans", "sneakers"] for c in TOPS}, **{c: ["shirt", "t-shirt", "sneakers"] for c in BOTTOMS},
              **{c: ["jeans", "t-shirt", "sweater"] for c in SHOES}, **{c: ["shirt", "trousers", "shoes"] for c in OUTER},
              **{c: ["shoes", "bag", "belt"] for c in FULL}, **{c: ["t-shirt", "jeans", "jacket"] for c in ACCESSORIES}}


@dataclass(frozen=True)
class DialogueState:
    last_results: tuple[str, ...] = ()
    active_item: Optional[str] = None
    history: tuple[str, ...] = ()
    compared: tuple[str, ...] = ()
    search: tuple[tuple[str, Any], ...] = ()
    size: str = "M"


@dataclass(frozen=True)
class Outcome:
    """Canonical result of executing one turn. Equal outcomes == the system did the same thing."""
    kind: str                 # SEARCH FILTER TRY_ON SELECT MODIFY COMPARE RECOMMEND RESPOND UNRESOLVED CLARIFY
    items: tuple[str, ...] = ()
    extra: tuple[Any, ...] = ()
    targets: Optional[tuple[str, ...]] = None  # resolved referents (None = the turn had no references)


# --------------------------------------------------------------------------- roles for predicted spans

_BASE_CUES = {"with", "these", "this", "that", "those", "my", "have", "for"}


def infer_roles(intent: str, text: str, spans: Sequence[Any]) -> list[dict[str, Any]]:
    """Models do not predict roles; mark a RECOMMEND category as `base` after 'with/these/my/have ...'."""
    out = []
    for s in spans:
        role = getattr(s, "role", None)
        if role is None and intent == "RECOMMEND_OUTFIT" and s.label == "CATEGORY":
            before = re.findall(r"[\w'-]+", text[:s.start].lower())[-5:]
            if any(w in _BASE_CUES for w in before) and not (before and before[-1] == "for"):
                role = "base"
        out.append(type("S", (), {"start": s.start, "end": s.end, "label": s.label, "value": s.value, "role": role})())
    return out


def frame_from(intent: str, text: str, spans: Sequence[Any], gold: bool) -> ActionFrame:
    if not gold:
        # A predicted position whose number could not be parsed ("the fitfh one") cannot be resolved:
        # value 0 never matches a displayed item, so the turn becomes UNRESOLVED (-> clarification).
        spans = [type("S", (), {"start": s.start, "end": s.end, "label": s.label, "role": getattr(s, "role", None),
                                "value": 0 if s.label == "ITEM_POSITION" and s.value is None else s.value})()
                 for s in infer_roles(intent, text, spans)]
    return build_expected_action(intent, spans)


# --------------------------------------------------------------------------- executor

class DialogueManager:
    def __init__(self, catalog: Sequence[Item]) -> None:
        self.items = list(catalog)
        self.by_id = {i.id: i for i in self.items}

    # ---------------------------------------------------------------- search / ranking
    @staticmethod
    def _amount(v: Any) -> Optional[float]:
        if isinstance(v, dict) and "amount" in v:
            return float(v["amount"]) * FX_TO_EGP.get(v.get("currency") or "EGP", 1.0)
        return None

    def search(self, cons: dict[str, Any], k: int = N_RESULTS) -> tuple[str, ...]:
        """Hard filters: category, price bounds, exclusions. Soft ranking: other attributes (+ season/occasion)."""
        cats = cons.get("category")
        cats = set(cats if isinstance(cats, list) else [cats]) if cats else None
        lo, hi = self._amount(cons.get("price_min")), self._amount(cons.get("price_max"))
        excl = cons.get("exclude", {})
        scored = []
        for it in self.items:
            if cats and it.category not in cats:
                continue
            if (lo is not None and it.price < lo) or (hi is not None and it.price > hi):
                continue
            if any(self._matches(it, key, val) for key, val in excl.items()):
                continue
            score = sum(self._matches(it, key, cons[key]) for key in ("color", "style", "material", "pattern") if key in cons)
            score += int("season" in cons and self._listed(cons["season"], it.seasons))
            score += int("occasion" in cons and self._listed(cons["occasion"], it.occasions))
            scored.append((-score, it.price, it.id))
        return tuple(i for *_, i in sorted(scored)[:k])

    @staticmethod
    def _listed(want: Any, have: tuple[str, ...]) -> bool:
        return any(w in have for w in (want if isinstance(want, list) else [want]))

    @staticmethod
    def _matches(it: Item, key: str, val: Any) -> bool:
        vals = val if isinstance(val, list) else [val]
        return key in ATTRS and it.attr(key) in vals

    # ---------------------------------------------------------------- reference resolution
    def resolve(self, ref: ItemRef, st: DialogueState) -> Optional[tuple[str, ...]]:
        res = st.last_results
        if ref.kind == "position":
            k = int(ref.value)
            if k == -1 and res:
                return (res[-1],)
            return (res[k - 1],) if 1 <= k <= len(res) else None
        if ref.kind == "deictic":
            if ref.value == "current":
                if st.active_item:
                    return (st.active_item,)
                return (res[0],) if len(res) == 1 else None
            if ref.value == "all":
                return res or None
            if ref.value == "previous":
                return (st.history[-2],) if len(st.history) >= 2 else None
            if ref.value == "other":
                pool = [i for i in (st.compared or res[:2]) if i != st.active_item]
                return (pool[0],) if len(pool) == 1 or (pool and st.active_item) else None
        if ref.kind == "category":  # base garment of a recommendation
            if st.active_item and self.by_id[st.active_item].category == ref.value:
                return (st.active_item,)
            hit = [i for i in res if self.by_id[i].category == ref.value]
            return (hit[0],) if hit else (f"desc:{ref.value}",)
        if ref.kind == "item_id":
            return (str(ref.value),)
        return None

    def _describe(self, cons: dict[str, Any], st: DialogueState) -> Optional[str]:
        """Pick a displayed item by description ("the red one"); None when nothing matches."""
        keys = [k for k in ATTRS if k in cons]
        if not keys:
            return None
        for i in st.last_results:
            if all(self._matches(self.by_id[i], k, cons[k]) for k in keys):
                return i
        return None

    # ---------------------------------------------------------------- one turn
    def step(self, frame: ActionFrame, st: DialogueState) -> tuple[Outcome, DialogueState]:
        t, cons = frame.type, dict(frame.constraints)
        if t is ActionType.RESPOND:
            return Outcome("RESPOND"), st
        if t is ActionType.SEARCH:
            res = self.search(cons)
            return Outcome("SEARCH", res), replace(st, last_results=res, search=tuple(sorted(cons.items(), key=str)),
                                                   compared=())
        if t is ActionType.FILTER:
            return self._filter(frame, cons, st)
        if t in (ActionType.TRY_ON, ActionType.SELECT):
            return self._focus(frame, cons, st)
        if t is ActionType.MODIFY:
            return self._modify(frame, cons, st)
        if t is ActionType.COMPARE:
            return self._compare(frame, cons, st)
        if t is ActionType.RECOMMEND:
            return self._recommend(frame, cons, st)
        return Outcome("UNRESOLVED", extra=(t.value,)), st

    def _targets(self, frame: ActionFrame, st: DialogueState) -> Optional[tuple[str, ...]]:
        """Resolve every target; a referent must also match a category the user named ("the 2nd dress")."""
        cat = frame.constraints.get("category") if frame.type is not ActionType.RECOMMEND else None
        cats = set(cat if isinstance(cat, list) else [cat]) if cat else None
        out: list[str] = []
        for ref in frame.targets:
            r = self.resolve(ref, st)
            if r is None:
                return None
            if cats and ref.kind in ("position", "deictic") and any(
                    not i.startswith("desc:") and self.by_id[i].category not in cats for i in r):
                return None
            out.extend(r)
        return tuple(out)

    def _filter(self, frame, cons, st):
        base = dict(st.search)
        for k in ("price_min", "price_max", "price_relative"):
            base.pop(k, None)
        for k, v in cons.items():
            if k != "price_relative":
                base[k] = v
        rel = cons.get("price_relative")
        if rel:
            tg = self._targets(frame, st) if frame.targets else ()
            if tg is None:
                return Outcome("UNRESOLVED", extra=("FILTER",)), st
            ref_ids = [i for i in tg if not i.startswith("desc:")] or ([st.active_item] if st.active_item else list(st.last_results))
            if not ref_ids:
                return Outcome("UNRESOLVED", extra=("FILTER",)), st
            prices = [self.by_id[i].price for i in ref_ids]
            if "category" not in base:
                base["category"] = sorted({self.by_id[i].category for i in ref_ids})
            if rel == "lower":
                base["price_max"] = {"amount": min(prices) - 1, "currency": "EGP"}
            else:
                base["price_min"] = {"amount": max(prices) + 1, "currency": "EGP"}
        res = self.search(base)
        return Outcome("FILTER", res), replace(st, last_results=res, search=tuple(sorted(base.items(), key=str)))

    def _focus(self, frame, cons, st):
        kind = "TRY_ON" if frame.type is ActionType.TRY_ON else "SELECT"
        if frame.targets:
            tg = self._targets(frame, st)
            if tg is None or not tg or tg[0].startswith("desc:"):
                return Outcome("UNRESOLVED", extra=(kind,)), st
            item = tg[0]
        else:
            item = self._describe(cons, st)
            if item is None:  # not on screen: look it up in the catalog
                found = self.search(cons, k=1) if any(k in cons for k in ATTRS) else ()
                if not found:
                    return Outcome("UNRESOLVED", extra=(kind,)), st
                item = found[0]
        hist = st.history + (item,) if not st.history or st.history[-1] != item else st.history
        return Outcome(kind, (item,), targets=(item,)), replace(st, active_item=item, history=hist)

    def _modify(self, frame, cons, st):
        tg = self._targets(frame, st)
        if not tg or tg[0].startswith("desc:"):
            return Outcome("UNRESOLVED", extra=("MODIFY",)), st
        cur = self.by_id[tg[0]]
        want = {k: cur.attr(k) for k in ATTRS}
        size = st.size
        changed = False
        requested: list[str] = []  # attributes the user asked to change: they outrank keeping the others
        for k in ("color", "style", "material", "pattern"):
            v = cons.get(k)
            if v is None:
                continue
            v = v[0] if isinstance(v, list) else v
            if k == "color" and v in ("darker", "lighter"):
                v = (DARKER if v == "darker" else LIGHTER).get(cur.color, cur.color)
            want[k], changed = v, True
            requested.append(k)
        s = cons.get("size")
        if s is not None:
            s = s[0] if isinstance(s, list) else s
            if s in ("larger", "smaller"):
                i = SIZES.index(size) if size in SIZES else 2
                s = SIZES[min(len(SIZES) - 1, i + 1)] if s == "larger" else SIZES[max(0, i - 1)]
            size, changed = str(s), True
        avoid = None
        if not changed and (cons.get("preference") == "dislike" or "attribute" in cons):
            attr = cons.get("attribute", "color")
            attr = {"fit": "style", "length": "style", "price": None}.get(attr, attr)
            if attr == "size":
                return Outcome("UNRESOLVED", extra=("MODIFY",)), st
            if attr in ("color", "style", "material", "pattern"):
                avoid, changed = (attr, cur.attr(attr)), True
        if not changed:
            return Outcome("UNRESOLVED", extra=("MODIFY",)), st
        best = None
        for it in self.items:
            if it.category != cur.category or it.id == cur.id and avoid:
                continue
            if avoid and it.attr(avoid[0]) == avoid[1]:
                continue
            # Lexicographic: requested attributes first ("in white" must not return the black shirt because it
            # matches style, material and pattern), then the attributes kept, the same model, the closest price.
            score = (sum(it.attr(k) == want[k] for k in requested),
                     sum(it.attr(k) == want[k] for k in ("color", "style", "material", "pattern") if k not in requested),
                     it.model_id == cur.model_id, -abs(it.price - cur.price))
            if best is None or score > best[0]:
                best = (score, it.id)
        if best is None:
            return Outcome("UNRESOLVED", extra=("MODIFY",)), st
        new = best[1]
        hist = st.history + (new,) if not st.history or st.history[-1] != new else st.history
        return (Outcome("MODIFY", (new,), (size,), targets=tg[:1]),
                replace(st, active_item=new, history=hist, size=size))

    def _compare(self, frame, cons, st):
        ids: list[str] = []
        if frame.targets:
            tg = self._targets(frame, st)
            if tg is None:
                return Outcome("UNRESOLVED", extra=("COMPARE",)), st
            ids.extend(tg)
        colors = cons.get("color")
        for c in (colors if isinstance(colors, list) else [colors] if colors else []):
            hit = self._describe({**{k: v for k, v in cons.items() if k == "category"}, "color": c}, st)
            if hit is None:
                return Outcome("UNRESOLVED", extra=("COMPARE",)), st
            ids.append(hit)
        if not ids:
            ids = list(st.last_results[:2])
        ids = sorted(set(i for i in ids if not i.startswith("desc:")))
        if len(ids) < 2:
            return Outcome("UNRESOLVED", extra=("COMPARE",)), st
        return Outcome("COMPARE", tuple(ids), targets=tuple(ids)), replace(st, compared=tuple(ids))

    def _recommend(self, frame, cons, st):
        base: Optional[str] = None
        if frame.targets:
            tg = self._targets(frame, st)
            if tg is None:
                return Outcome("UNRESOLVED", extra=("RECOMMEND",)), st
            base = tg[0]
        base_item = self.by_id.get(base) if base else None
        base_cat = base_item.category if base_item else (base[5:] if base and base.startswith("desc:") else None)
        query = {k: v for k, v in cons.items() if k in ("category", "style", "material", "pattern", "season", "occasion", "price_max")}
        cands: list[str] = []
        cats = [query.pop("category")] if "category" in query else COMPLEMENT.get(base_cat or "", ["shirt", "trousers", "shoes"])
        for cat in (cats[0] if isinstance(cats[0], list) else cats):
            q = dict(query, category=cat)
            col = cons.get("color")  # a coloured base gets neutral companions (sorted below), not the same colour
            if col:
                q["color"] = col
            found = [i for i in self.search(q, k=N_RESULTS) if i != base]
            if base_item and not col:  # prefer neutral colours next to a coloured base
                found.sort(key=lambda i: self.by_id[i].color not in NEUTRAL)
            cands.extend(found[:1] if len(cats) > 1 else found[:N_RECOMMEND])
        res = tuple(cands[:N_RECOMMEND])
        return (Outcome("RECOMMEND", res, (base or "",), targets=(base,) if base else None),
                replace(st, last_results=res))
