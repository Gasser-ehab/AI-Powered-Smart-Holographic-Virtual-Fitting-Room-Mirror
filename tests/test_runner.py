import json

from fashion_nlu.evaluation.runner import error_rows, run_experiment, suggest_error_category
from fashion_nlu.models.base import NLUModel, PredSpan, Prediction
from fashion_nlu.schema.records import RecordMeta, Span, UtteranceRecord


def rec(rid, text, intent, spans=(), tags=()):
    return UtteranceRecord(id=rid, text=text, intent=intent,
                           meta=RecordMeta(source="team_written", variation_tags=list(tags)),
                           spans=[Span(start=s, end=e, label=l, text=text[s:e], value=v) for s, e, l, v in spans])


class Echo(NLUModel):
    name = "echo"

    def predict(self, texts):
        return [Prediction("SEARCH_CLOTHING", [PredSpan(8, 13, "COLOR", "black")] if "black" in t else []) for t in texts]


DATA = [rec("a", "show me black shirts", "SEARCH_CLOTHING", [(8, 13, "COLOR", "black")]),
        rec("b", "hi", "SMALL_TALK_HELP"),
        rec("c", "shwo me red", "SEARCH_CLOTHING", [(8, 11, "COLOR", "red")], tags=["misspelling"])]


def test_error_rows_and_categories():
    rows = error_rows(DATA, Echo().predict([r.text for r in DATA]))
    assert [r["id"] for r in rows] == ["b", "c"]
    assert rows[0]["suggested_category"] == "intent_confusion_unseen_wording"
    assert rows[1]["suggested_category"] == "spelling_variation" and rows[1]["missed_spans"] == "red=COLOR"
    assert all(r["manual_category"] == "" for r in rows)


def test_run_experiment_writes_outputs(tmp_path):
    f = tmp_path / "d.jsonl"
    f.write_text("x", encoding="utf-8")
    res = run_experiment("t", {"echo": Echo, "echo2": Echo}, DATA, DATA, {"test": DATA},
                         ["SEARCH_CLOTHING", "SMALL_TALK_HELP"], tmp_path / "out", {"d": f}, seed=1,
                         n_resamples=20, warmup=1)
    out = tmp_path / "out"
    assert (out / "summary.csv").exists() and (out / "RUN_LOG.md").exists()
    assert json.loads((out / "results.json").read_text(encoding="utf-8"))["models"]["echo"]["test"]["test"]["n"] == 3
    assert res["significance"]["echo vs echo2 | test"]["intent"]["p_value"] == 1.0
    assert "tag:misspelling" in res["models"]["echo"]["test"]["test"]["slices"]
