import pytest

from fashion_nlu.dialogue.catalog import Item
from fashion_nlu.dialogue.manager import DialogueManager, DialogueState, frame_from, infer_roles
from fashion_nlu.dialogue.simulator import simulate
from fashion_nlu.evaluation.dialogue_eval import clarify_counts, summarize, tune_tau, turn_rows
from fashion_nlu.models.base import PredSpan, Prediction
from fashion_nlu.schema.records import RecordMeta, Span, UtteranceRecord


def item(i, cat, color, price, model="m1", style="regular"):
    return Item(f"P{i:04d}", cat, color, style, "cotton", "plain", float(price), ("summer",), ("everyday",), model)


CATALOG = [item(1, "shirt", "black", 500), item(2, "shirt", "white", 600), item(3, "shirt", "red", 700),
           item(4, "shirt", "blue", 400, "m2"), item(5, "jeans", "blue", 900, "m3"), item(6, "sneakers", "white", 1500, "m4"),
           item(7, "trousers", "black", 800, "m5")]
DM = DialogueManager(CATALOG)


def rec(rid, text, intent, spans=()):
    return UtteranceRecord(id=rid, text=text, intent=intent, meta=RecordMeta(source="team_written"),
                           spans=[Span(start=s, end=e, label=l, text=text[s:e], value=v) for s, e, l, v in spans])


def run(r, st):
    return DM.step(frame_from(r.intent, r.text, r.spans, gold=True), st)


SEARCH = rec("s", "show me shirts", "SEARCH_CLOTHING", [(8, 14, "CATEGORY", "shirt")])
TRY2 = rec("t", "try the second one", "TRY_ON_ITEM", [(8, 14, "ITEM_POSITION", 2)])
RED = rec("c", "in red", "CHANGE_ATTRIBUTE", [(3, 6, "COLOR", "red")])
CHEAPER = rec("f", "something cheaper", "FILTER_PRICE", [(10, 17, "PRICE_RELATIVE", "lower")])


def test_search_then_position_then_change():
    out, st = run(SEARCH, DialogueState())
    assert out.kind == "SEARCH" and set(out.items) == {"P0001", "P0002", "P0003", "P0004"}
    assert out.items[0] == "P0004"  # cheapest first among equal scores
    out, st = run(TRY2, st)
    assert out.kind == "TRY_ON" and out.items == (st.last_results[1],) and st.active_item == out.items[0]
    out, st = run(RED, st)
    assert out.kind == "MODIFY" and DM.by_id[out.items[0]].color == "red" and DM.by_id[out.items[0]].category == "shirt"


def test_requested_colour_outranks_kept_attributes():
    # Found in the chat demo: "in white" on a black slim linen shirt returned the same black shirt, because it
    # matched style, material and pattern (3 of 4) while every white shirt matched at most 2.
    from fashion_nlu.dialogue.catalog import load_catalog
    from fashion_nlu.paths import PROJECT_ROOT
    dm = DialogueManager(load_catalog(PROJECT_ROOT / "data" / "catalog" / "catalog_v1.json"))
    cur = next(i for i in dm.items if i.category == "shirt" and i.color == "black" and i.style == "slim"
               and i.material == "linen")
    assert any(i.category == "shirt" and i.color == "white" for i in dm.items)
    white = rec("w", "in white", "CHANGE_ATTRIBUTE", [(3, 8, "COLOR", "white")])
    out, st = dm.step(frame_from(white.intent, white.text, white.spans, gold=True),
                      DialogueState(last_results=(cur.id,), active_item=cur.id))
    assert out.kind == "MODIFY" and dm.by_id[out.items[0]].color == "white"
    assert dm.by_id[out.items[0]].category == "shirt" and st.active_item == out.items[0]


def test_references_fail_without_context():
    out, _ = run(TRY2, DialogueState())
    assert out.kind == "UNRESOLVED"
    out, _ = run(RED, DialogueState())
    assert out.kind == "UNRESOLVED"


def test_cheaper_is_relative_to_active_item():
    _, st = run(SEARCH, DialogueState())
    st = DialogueState(last_results=st.last_results, active_item="P0003", search=st.search)
    out, _ = run(CHEAPER, st)
    assert out.kind == "FILTER" and all(DM.by_id[i].price < 700 and DM.by_id[i].category == "shirt" for i in out.items)


def test_position_must_match_named_category():
    _, st = run(SEARCH, DialogueState())
    r = rec("x", "try the second jeans", "TRY_ON_ITEM", [(8, 14, "ITEM_POSITION", 2), (15, 20, "CATEGORY", "jeans")])
    assert run(r, st)[0].kind == "UNRESOLVED"


def test_role_inference():
    t = "what goes with these jeans"
    spans = infer_roles("RECOMMEND_OUTFIT", t, [PredSpan(21, 26, "CATEGORY", "jeans")])
    assert spans[0].role == "base"
    t = "suggest sneakers to go with it"
    assert infer_roles("RECOMMEND_OUTFIT", t, [PredSpan(8, 16, "CATEGORY", "sneakers")])[0].role is None


def test_simulator_and_eval_gold_is_perfect():
    pool = [SEARCH, TRY2, RED, CHEAPER, rec("h", "hello", "SMALL_TALK_HELP")]
    ds = simulate(pool, DM, 10, seed=3, min_turns=2, max_turns=4)
    gold = {r.id: Prediction(r.intent, [PredSpan(s.start, s.end, s.label, s.value, s.role) for s in r.spans]) for r in pool}
    rows = turn_rows(DM, ds, gold)
    s = summarize(rows, ds, None)
    assert s["turn_success_stateful"] == 1.0 and s["dialogue_success_chain"] == 1.0
    assert s["turn_success_stateless_context_turns"] == 0.0


def test_clarification_policy_and_tau():
    rows = [{"confidence": c, "unresolved": u, "stateful_ok": ok} for c, u, ok in
            [(0.9, False, True), (0.4, False, False), (0.95, True, False), (0.8, False, True)]]
    assert clarify_counts(rows, None) == pytest.approx({"success": 0.5, "wrong_action": 0.25, "clarification": 0.25, "utility": 0.25})
    tau, curve = tune_tau(rows)
    assert 0.4 < tau <= 0.8 and clarify_counts(rows, tau)["wrong_action"] == 0


def test_unparseable_predicted_position_is_unresolved():
    _, st = run(SEARCH, DialogueState())
    frame = frame_from("TRY_ON_ITEM", "try the fitfh one", [PredSpan(8, 13, "ITEM_POSITION", None)], gold=False)
    assert DM.step(frame, st)[0].kind == "UNRESOLVED"
