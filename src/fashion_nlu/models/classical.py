"""E2 — classical statistical baselines.

Intent:  TF-IDF features (word 1-2-grams + char_wb 2-5-grams on normalised text) with
         (a) multinomial Logistic Regression or (b) linear SVM. The regularisation strength C is
         chosen on the validation split by macro-F1. SVM scores are turned into probabilities with
         sigmoid calibration (CalibratedClassifierCV, 5-fold on train) so that both models can
         report a confidence and an ECE.
Slots:   linear-chain CRF (python-crfsuite via sklearn-crfsuite) over the shared tokenizer, with
         lexical, shape, window and lexicon-match features. c1/c2 chosen on validation entity F1.

Both intent models share the same CRF, so E2a and E2b have identical slot scores by construction.
"""

from __future__ import annotations

import itertools
import re
from typing import Any, Optional, Sequence

import numpy as np
import sklearn_crfsuite
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from fashion_nlu.data.bio import CharSpan, bio_to_spans, spans_to_bio
from fashion_nlu.models.base import NLUModel, PredSpan, Prediction, attach_values
from fashion_nlu.models.lexicon_matcher import LexiconMatcher
from fashion_nlu.preprocessing.normalize import normalize_text
from fashion_nlu.preprocessing.tokenize import tokenize
from fashion_nlu.preprocessing.values import ValueNormalizer
from fashion_nlu.schema.records import UtteranceRecord

C_GRID = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)
CRF_GRID = (0.0, 0.05, 0.1, 0.5)  # used for both c1 and c2


def _features() -> FeatureUnion:
    return FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2)),
    ])


def _norm(texts: Sequence[str]) -> list[str]:
    return [normalize_text(t).text for t in texts]


class TfidfIntentClassifier:
    def __init__(self, kind: str = "lr", seed: int = 0) -> None:
        if kind not in {"lr", "svm"}:
            raise ValueError(kind)
        self.kind, self.seed = kind, seed
        self.pipeline: Optional[Pipeline] = None
        self.best_c: Optional[float] = None
        self.tuning: list[dict[str, float]] = []

    def _make(self, c: float, calibrated: bool) -> Pipeline:
        if self.kind == "lr":
            clf = LogisticRegression(C=c, max_iter=5000, random_state=self.seed)
        else:
            clf = LinearSVC(C=c, random_state=self.seed)
            if calibrated:
                clf = CalibratedClassifierCV(clf, method="sigmoid", cv=5)
        return Pipeline([("features", _features()), ("clf", clf)])

    def fit(self, x_train, y_train, x_val, y_val) -> "TfidfIntentClassifier":
        xt, xv = _norm(x_train), _norm(x_val)
        for c in C_GRID:  # tune on validation; the SVM is tuned uncalibrated (calibration does not change argmax much)
            p = self._make(c, calibrated=False).fit(xt, y_train)
            self.tuning.append({"C": c, "val_macro_f1": float(f1_score(y_val, p.predict(xv), average="macro"))})
        best = max(self.tuning, key=lambda r: (r["val_macro_f1"], -r["C"]))  # ties -> smaller C (simpler model)
        self.best_c = best["C"]
        self.pipeline = self._make(self.best_c, calibrated=True).fit(xt, y_train)
        return self

    def predict_proba(self, texts: Sequence[str]) -> list[dict[str, float]]:
        assert self.pipeline is not None, "fit first"
        probs = self.pipeline.predict_proba(_norm(texts))
        classes = list(self.pipeline.classes_)
        return [dict(zip(classes, map(float, row))) for row in probs]


# --------------------------------------------------------------------------- CRF slot tagger

def _shape(w: str) -> str:
    s = re.sub(r"[A-Z]", "X", w)
    s = re.sub(r"[a-z]", "x", s)
    s = re.sub(r"\d", "d", s)
    return re.sub(r"(.)\1+", r"\1\1", s)


class CRFSlotTagger:
    def __init__(self, matcher: Optional[LexiconMatcher] = None, max_iterations: int = 200) -> None:
        self.matcher = matcher or LexiconMatcher()
        self.max_iterations = max_iterations
        self.crf: Optional[sklearn_crfsuite.CRF] = None
        self.best: dict[str, float] = {}
        self.tuning: list[dict[str, float]] = []

    def sent_features(self, text: str) -> tuple[list, list[dict[str, Any]]]:
        toks, matches = self.matcher.match(text)
        low = [normalize_text(t.text).text for t in toks]
        lex = ["O"] * len(toks)
        for m in matches:
            for k in range(m.start_tok, m.end_tok):
                lex[k] = ("B-" if k == m.start_tok else "I-") + m.label
        feats = []
        for i, (t, w) in enumerate(zip(toks, low)):
            f: dict[str, Any] = {
                "bias": 1.0, "w": w, "p2": w[:2], "p3": w[:3], "s2": w[-2:], "s3": w[-3:],
                "shape": _shape(t.text), "digit": w.isdigit(), "has_digit": any(ch.isdigit() for ch in w),
                "lex": lex[i], "lex_label": lex[i][2:] if lex[i] != "O" else "O",
            }
            for d in (-2, -1, 1, 2):
                j = i + d
                if 0 <= j < len(toks):
                    f[f"{d}:w"] = low[j]
                    f[f"{d}:lex"] = lex[j]
                else:
                    f[f"{d}:w"] = "<pad>"
            if i == 0:
                f["BOS"] = True
            if i == len(toks) - 1:
                f["EOS"] = True
            if i > 0:
                f["-1:w|w"] = low[i - 1] + "|" + w
            feats.append(f)
        return toks, feats

    def _xy(self, records: Sequence[UtteranceRecord]):
        xs, ys = [], []
        for r in records:
            toks, feats = self.sent_features(r.text)
            xs.append(feats)
            ys.append(spans_to_bio(toks, [CharSpan(s.label, s.start, s.end) for s in r.spans]))
        return xs, ys

    def _new(self, c1: float, c2: float) -> sklearn_crfsuite.CRF:
        return sklearn_crfsuite.CRF(algorithm="lbfgs", c1=c1, c2=c2, max_iterations=self.max_iterations,
                                    all_possible_transitions=True)

    def fit(self, train: Sequence[UtteranceRecord], validation: Sequence[UtteranceRecord]) -> "CRFSlotTagger":
        from fashion_nlu.evaluation.metrics import slot_metrics  # local import avoids a cycle

        xt, yt = self._xy(train)
        for c1, c2 in itertools.product(CRF_GRID, CRF_GRID):
            if c1 == 0 and c2 == 0:
                continue
            self.crf = self._new(c1, c2).fit(xt, yt)
            preds = [Prediction("", self.predict_spans(r.text)) for r in validation]
            f1 = slot_metrics(validation, preds)["micro"]["f1"]
            self.tuning.append({"c1": c1, "c2": c2, "val_slot_f1": float(f1)})
        best = max(self.tuning, key=lambda r: (r["val_slot_f1"], r["c1"] + r["c2"]))  # ties -> stronger regularisation
        self.best = {"c1": best["c1"], "c2": best["c2"]}
        self.crf = self._new(**self.best).fit(xt, yt)
        return self

    def predict_spans(self, text: str) -> list[PredSpan]:
        assert self.crf is not None, "fit first"
        toks, feats = self.sent_features(text)
        if not toks:
            return []
        tags = self.crf.predict_single(feats)
        return [PredSpan(s.start, s.end, s.label) for s in bio_to_spans(toks, tags)]


# --------------------------------------------------------------------------- joint pipeline

class ClassicalNLU(NLUModel):
    """TF-IDF intent classifier + CRF slot tagger, trained independently (pipeline, not joint)."""

    def __init__(self, intent_kind: str = "lr", seed: int = 0, crf: Optional[CRFSlotTagger] = None) -> None:
        self.name = {"lr": "E2a_tfidf_lr+crf", "svm": "E2b_tfidf_svm+crf"}[intent_kind]
        self.intent = TfidfIntentClassifier(intent_kind, seed)
        self.crf = crf  # may be shared between E2a and E2b (trained once)
        self.normalizer = ValueNormalizer(LexiconMatcher().ontology)

    def fit(self, train, validation) -> "ClassicalNLU":
        self.intent.fit([r.text for r in train], [r.intent for r in train],
                        [r.text for r in validation], [r.intent for r in validation])
        if self.crf is None:
            self.crf = CRFSlotTagger().fit(train, validation)
        elif self.crf.crf is None:
            self.crf.fit(train, validation)
        return self

    def predict(self, texts: Sequence[str]) -> list[Prediction]:
        probs = self.intent.predict_proba(texts)
        out = []
        for text, p in zip(texts, probs):
            intent = max(p, key=p.get)
            spans = [] if intent == "SMALL_TALK_HELP" else attach_values(text, self.crf.predict_spans(text), self.normalizer)
            out.append(Prediction(intent, spans, p))
        return out

    def config(self) -> dict[str, Any]:
        return {
            "intent_model": self.intent.kind, "C": self.intent.best_c, "C_grid": list(C_GRID),
            "intent_tuning": self.intent.tuning,
            "features": "tfidf word(1,2) sublinear + char_wb(2,5) min_df=2 on normalised text",
            "svm_calibration": "sigmoid, 5-fold" if self.intent.kind == "svm" else None,
            "crf": {**(self.crf.best if self.crf else {}), "grid": list(CRF_GRID),
                    "max_iterations": self.crf.max_iterations if self.crf else None,
                    "tuning": self.crf.tuning if self.crf else []},
        }
