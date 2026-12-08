import pytest

from fashion_nlu.evaluation.metrics import (
    bootstrap_ci,
    evaluate,
    expected_calibration_error,
    frame_accuracy,
    mcnemar_exact,
    slot_f1_metric,
    slot_metrics,
)
from fashion_nlu.models.base import PredSpan, Prediction
from fashion_nlu.schema.records import RecordMeta, Span, UtteranceRecord


def rec(rid, text, intent, spans):
    return UtteranceRecord(
        id=rid, text=text, intent=intent, meta=RecordMeta(source="team_written"),
        spans=[Span(start=s, end=e, label=l, text=text[s:e], value=v) for s, e, l, v in spans])


GOLD = [
    rec("a", "show me black shirts", "SEARCH_CLOTHING", [(8, 13, "COLOR", "black"), (14, 20, "CATEGORY", "shirt")]),
    rec("b", "try the second one", "TRY_ON_ITEM", [(8, 14, "ITEM_POSITION", 2)]),
    rec("c", "hi", "SMALL_TALK_HELP", []),
]
PRED = [
    # one correct span, one wrong-label span (counts as FP + FN)
    Prediction("SEARCH_CLOTHING", [PredSpan(8, 13, "COLOR", "black"), PredSpan(14, 20, "STYLE", None)]),
    # right span, wrong value; wrong intent
    Prediction("SELECT_ITEM", [PredSpan(8, 14, "ITEM_POSITION", 3)]),
    Prediction("SMALL_TALK_HELP", []),
]


def test_slot_micro_prf():
    m = slot_metrics(GOLD, PRED)["micro"]
    # tp=2 (COLOR, ITEM_POSITION), fp=1 (STYLE), fn=1 (CATEGORY)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["f1"] == pytest.approx(2 / 3)


def test_value_accuracy_on_matched_spans():
    m = slot_metrics(GOLD, PRED)
    assert m["n_matched_spans"] == 2
    assert m["value_accuracy_on_matched"] == pytest.approx(0.5)


def test_frame_accuracy_requires_intent_and_all_spans():
    # only "hi" is fully correct
    assert frame_accuracy(GOLD, PRED) == pytest.approx(1 / 3)


def test_evaluate_intent_block():
    labels = ["SEARCH_CLOTHING", "TRY_ON_ITEM", "SELECT_ITEM", "SMALL_TALK_HELP"]
    out = evaluate(GOLD, PRED, labels)
    assert out["intent"]["accuracy"] == pytest.approx(2 / 3)
    # per-class F1: SEARCH 1, TRY_ON 0, SELECT 0, SMALL_TALK 1 -> macro 0.5
    assert out["intent"]["macro_f1"] == pytest.approx(0.5)
    assert out["intent"]["confusion_matrix"][1][2] == 1
    assert "ece" not in out["intent"]


def test_perfect_slots_give_f1_one():
    perfect = [Prediction(r.intent, [PredSpan(s.start, s.end, s.label, s.value) for s in r.spans]) for r in GOLD]
    assert slot_metrics(GOLD, perfect)["micro"]["f1"] == 1.0
    assert frame_accuracy(GOLD, perfect) == 1.0


def test_ece():
    assert expected_calibration_error([1.0, 1.0], [True, True]) == pytest.approx(0.0)
    # all predictions at 0.9 confidence, half correct -> |0.5 - 0.9| = 0.4
    assert expected_calibration_error([0.9] * 4, [True, False, True, False]) == pytest.approx(0.4)


def test_mcnemar():
    assert mcnemar_exact([True] * 5, [True] * 5)["p_value"] == 1.0
    r = mcnemar_exact([True] * 10, [False] * 10)  # 10 discordant pairs all one way: p = 2 * 0.5^10
    assert r["p_value"] == pytest.approx(2 / 1024)


def test_bootstrap_ci_brackets_point_estimate():
    lo, hi = bootstrap_ci(GOLD * 10, PRED * 10, slot_f1_metric, n_resamples=200, seed=1)
    assert lo <= 2 / 3 <= hi


def test_cluster_bootstrap_is_wider_when_errors_cluster():
    from fashion_nlu.evaluation.metrics import bootstrap_ci, cluster_bootstrap_ci, intent_accuracy_metric
    # 10 templates x 10 utterances; 3 templates entirely wrong -> errors perfectly clustered
    recs = [rec(f"t{t}-{u}", "hi", "SMALL_TALK_HELP", []) for t in range(10) for u in range(10)]
    preds = [Prediction("SMALL_TALK_HELP" if t >= 3 else "SEARCH_CLOTHING") for t in range(10) for _ in range(10)]
    groups = [f"t{t}" for t in range(10) for _ in range(10)]
    lo_u, hi_u = bootstrap_ci(recs, preds, intent_accuracy_metric, 300, seed=0)
    lo_c, hi_c = cluster_bootstrap_ci(recs, preds, intent_accuracy_metric, groups, 300, seed=0)
    assert lo_c <= 0.7 <= hi_c
    assert (hi_c - lo_c) > 1.5 * (hi_u - lo_u)
