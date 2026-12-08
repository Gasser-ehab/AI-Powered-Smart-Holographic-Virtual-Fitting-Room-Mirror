"""E1 — rule-based baseline: keyword/regex intent rules + lexicon matcher slots.

Intent rules are checked in a fixed order; the first that fires wins. The order encodes the
decision rules of the annotation guidelines (§3.1). No probabilities are produced (the baseline has
no confidence estimate), which is itself a finding: it cannot drive a clarification policy.

Development protocol: rules were written from the guidelines and refined using TRAIN/VALIDATION
errors only (three rounds); the test split was not inspected. No fuzzy matching: misspelled
keywords are missed on purpose, so the baseline measures what exact lexical rules can do.
"""

from __future__ import annotations

import re
from typing import Sequence

from fashion_nlu.models.base import NLUModel, PredSpan, Prediction, attach_values
from fashion_nlu.models.lexicon_matcher import LexiconMatcher, matches_to_char_spans
from fashion_nlu.preprocessing.normalize import normalize_text
from fashion_nlu.preprocessing.values import ValueNormalizer


def _any(patterns: Sequence[str], text: str) -> bool:
    return any(re.search(p, text) for p in patterns)


# Checked first: meta / app questions that contain fashion-looking words ("how does the try-on work").
STRONG_SMALL_TALK = [
    r"^(good (morning|evening|afternoon|night)|hi|hello|hey|thanks?|thank you|bye|goodbye)[\s!.,]*$",
    r"\bhow (does|do) [\w -]+ work\b", r"\bpay by\b", r"\bmy (photo|picture)\b.*\b(saved|stored|kept)\b",
    r"\bdelete my (photo|picture|data)\b", r"\b(this|the) app\b", r"\bhow do i use\b",
    r"\bwhat (should|can|do) i say\b", r"\brepeat (that|it)\b",
]
SMALL_TALK = [
    r"^(hi|hello|hey|good (morning|evening|afternoon)|bye|goodbye|see you|thanks?|thank you|cheers)\b",
    r"\b(what can you do|help|who are you|real person|joke|weather|taxi|music)\b",
    r"\b(nearest store|deliver|what time|close|just browsing|never mind|start over|cancel|wait|repeat|"
    r"not what i meant|let me think|speak arabic|explain)\b",
    r"^(ok(ay)?|cool|nice|great|awesome|you'?re (awesome|great)|sorry)\b",
]
SELECT_EARLY = r"(\b(i'?ll|let'?s|i will) go with\b|^go with\b)"
COMPARE = [
    r"\bcompare\b", r"\bdifference\b", r"\bdifferent from\b", r"\b(vs|versus)\b", r"\bside by side\b",
    r"\bwhich (one |of them |of these )?is (better|nicer)\b", r"\bwhich of (them|these|those)\b",
    r"\b(decide|choose) between\b", r"\bbetter than\b", r"\bwhich [\w -]+ is better\b", r"\bnext to the\b",
]
RECOMMEND = [
    r"\bgo(es)? (well |best |nicely )with\b", r"\bgoes with\b", r"\bto go with\b",
    r"\bwhat (would |will |can )?go(es)? with\b", r"\bmatch(es|ing)?\b", r"\bpair (it|this|that|them)\b",
    r"\boutfit\b", r"\bcomplete the look\b", r"\bstyle (it|this|that)\b", r"\bwear with\b",
    r"\bwhat (should|can|do) i wear\b", r"\blook good with\b", r"\b(put together|build) (a |an |me )\b",
    r"\bwhat top\b",
]
TRY_ON = [
    r"\btry\b", r"\btry-on\b", r"\bon me\b", r"\blooks? on me\b", r"\bmy (photo|picture|image)\b",
    r"\bdress me\b", r"\blook like in\b", r"\b(put|show) .* on\b",
]
FILTER = [r"\bbudget\b", r"\bspend\b", r"\bpay\b", r"\btoo (expensive|pricey|cheap)\b", r"\bcosts? too much\b",
          r"\bprice\b", r"\balternatives\b"]
CHANGE = [
    r"\bchange\b", r"\bswitch\b", r"\bswap\b", r"\bmake (it|this|that|the)\b", r"\bcome in\b",
    r"\bavailable in\b", r"\b(do|does) (you have )?(it|this|that)( one)? (come )?in\b", r"\bthe same\b",
    r"\bsame,? but\b", r"\bversion\b", r"\btoo (tight|loose|big|small)\b", r"\bdoes not suit\b",
    r"\bget (me )?(it|this|that)\b", r"\bi (want|need) (it|that one|this)\b", r"^in [\w -]+\??$",
    r"\bone in (a |an |size )?\w+", r"^go \w+", r"\b(it|this|that)( one)? in\b",
    r"\b(darker|lighter|brighter|larger|bigger|smaller|size (up|down))\b",
]
SELECT = [
    r"\bselect\b", r"\bpick\b", r"\bchoose\b", r"\bopen\b", r"\bi'?ll take\b", r"\bzoom\b", r"\bdetails\b",
    r"\btell me more\b", r"\bclick\b", r"\bback to\b", r"\blook at the\b", r"\bnot that one\b",
]
SEARCH_VERBS = r"\b(show|find|search|looking for|browse|do you (have|sell))\b"
SEARCH_SLOTS = {"CATEGORY", "COLOR", "STYLE", "MATERIAL", "PATTERN", "SEASON", "OCCASION", "SIZE"}


class RuleBasedNLU(NLUModel):
    name = "E1_rules"

    def __init__(self) -> None:
        self.matcher = LexiconMatcher()
        self.normalizer = ValueNormalizer(self.matcher.ontology)

    def predict(self, texts: Sequence[str]) -> list[Prediction]:
        return [self.predict_one(t) for t in texts]

    def predict_one(self, text: str) -> Prediction:
        tokens, matches = self.matcher.match(text)
        spans = [PredSpan(s, e, lab, val) for s, e, lab, val in matches_to_char_spans(tokens, matches)]
        spans = attach_values(text, spans, self.normalizer)
        intent = self.classify(normalize_text(text).text, {s.label for s in spans})
        if intent == "SMALL_TALK_HELP":
            spans = []  # SMALL_TALK_HELP allows no slots (ontology)
        return Prediction(intent=intent, spans=spans)

    @staticmethod
    def classify(t: str, labels: set[str]) -> str:
        has_ref = bool(labels & {"ITEM_POSITION", "ITEM_REFERENCE"})
        has_price = bool(labels & {"PRICE_MIN", "PRICE_MAX", "PRICE_RELATIVE"})
        has_attrs = bool(labels & SEARCH_SLOTS)
        if _any(STRONG_SMALL_TALK, t):
            return "SMALL_TALK_HELP"
        if re.search(SELECT_EARLY, t):
            return "SELECT_ITEM"
        if _any(COMPARE, t):
            return "COMPARE_ITEMS"
        if _any(RECOMMEND, t):
            return "RECOMMEND_OUTFIT"
        if _any(TRY_ON, t):
            return "TRY_ON_ITEM"
        # Guideline rule: price + category in one request is a SEARCH; price alone refines current results.
        if "PRICE_RELATIVE" in labels or ((has_price or _any(FILTER, t)) and "CATEGORY" not in labels):
            return "FILTER_PRICE"
        if _any(CHANGE, t) or "ATTRIBUTE_TARGET" in labels or (
                "PREFERENCE" in labels and "CATEGORY" not in labels and not has_attrs):
            return "CHANGE_ATTRIBUTE"
        if _any(SELECT, t) or (has_ref and not has_attrs) or (has_ref and re.search(r"\bthe \w+ one\b", t)):
            return "SELECT_ITEM"
        # "the burgundy one, please": an attribute used to pick a displayed item (no category noun)
        if re.search(r"^(i choose |i want )?the [\w -]+ one\b", t) and "CATEGORY" not in labels:
            return "SELECT_ITEM"
        if has_attrs or has_price or re.search(SEARCH_VERBS, t):
            return "SEARCH_CLOTHING"
        if _any(SMALL_TALK, t) or not labels:
            return "SMALL_TALK_HELP"
        return "SEARCH_CLOTHING"
