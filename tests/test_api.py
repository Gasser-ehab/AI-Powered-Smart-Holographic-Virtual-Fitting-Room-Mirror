import pytest

from fashion_nlu.api.service import TRY_ON_NOTICE, FashionAssistant
from fashion_nlu.models.rules import RuleBasedNLU


@pytest.fixture()
def assistant():
    return FashionAssistant(RuleBasedNLU())


def test_understand_matches_api_contract(assistant):
    r = assistant.understand("show me a red dress under 1000 pounds")
    assert r.intent == "SEARCH_CLOTHING" and 0 <= r.confidence <= 1 and r.needs_clarification is False
    assert {s.label for s in r.slots} == {"COLOR", "CATEGORY", "PRICE_MAX"}
    assert r.slot_values()["price_max"] == {"amount": 1000, "currency": "EGP"}


def test_dialogue_flow_with_references_and_notice(assistant):
    assert assistant.turn("a", "show me black shirts")["action"]["kind"] == "SEARCH"
    shown = assistant.state("a").last_results
    r = assistant.turn("a", "try the second one")
    assert r["action"] == {"kind": "TRY_ON", "items": [shown[1]], "extra": []}
    assert r["notice"] == TRY_ON_NOTICE and "not guarantee fit" in r["reply"]
    r = assistant.turn("a", "in red")
    assert r["action"]["kind"] == "MODIFY" and r["items"][0]["color"] == "red"


def test_unresolvable_reference_asks_and_keeps_state(assistant):
    assistant.turn("b", "show me black shirts")
    before = assistant.state("b")
    r = assistant.turn("b", "try the ninth one")
    assert r["action"]["kind"] == "UNRESOLVED" and r["reply"].endswith("?") or "Which" in r["reply"]
    assert assistant.state("b") == before


def test_replies_say_when_the_catalog_has_no_exact_match(assistant):
    # Search ranks colour softly: every listed item that is not black must be flagged as "similar".
    r = assistant.turn("d", "show me black shirts under 800 pounds")
    black = sum(i["color"] == "black" for i in r["items"])
    if black == len(r["items"]):
        assert r["reply"].startswith("Here is what I found")
    else:
        assert "exact" in r["reply"]
    # A change the catalog cannot satisfy must not be reported as done.
    assistant.turn("d", "try the first one")
    r = assistant.turn("d", "in white")
    assert r["action"]["kind"] == "MODIFY"
    if r["items"][0]["color"] != "white":
        has_white = any(i.color == "white" and i.category == r["items"][0]["category"] for i in assistant.dm.items)
        assert "isn't available in white" in r["reply"] if has_white else "don't have any" in r["reply"]
        assert "Here is the" not in r["reply"]
    else:
        assert r["reply"].startswith("Here is the")
    assert "in size" not in r["reply"]  # no size was asked for


def test_size_is_mentioned_only_when_asked(assistant):
    assistant.turn("e", "show me black shirts")
    assistant.turn("e", "try the first one")
    r = assistant.turn("e", "do you have it in size L")
    assert r["action"]["kind"] == "MODIFY" and "in size L" in r["reply"]


def test_undo_restores_previous_state_and_sessions_are_isolated(assistant):
    assistant.turn("c", "show me black shirts")
    s1 = assistant.state("c")
    assistant.turn("c", "try the first one")
    assert assistant.state("c").active_item is not None
    assistant.undo("c")
    assert assistant.state("c") == s1
    assert assistant.state("other").last_results == ()


def test_http_endpoints():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    import fashion_nlu.api.app as app_module

    app_module.assistant.cache_clear()
    app_module.assistant = lambda a=FashionAssistant(RuleBasedNLU()): a  # rule model: no weights needed
    client = TestClient(app_module.app)
    assert client.get("/health").json()["status"] == "ok"
    r = client.post("/nlp/understand", json={"text": "show me black shirts", "session_id": "t1"})
    assert r.status_code == 200 and r.json()["intent"] == "SEARCH_CLOTHING"
    assert client.post("/dialogue/turn", json={"text": "show me black shirts", "session_id": "t1"}).json()["action"]["kind"] == "SEARCH"
    assert client.post("/nlp/understand", json={"text": "", "session_id": "t1"}).status_code == 422
    assert "<title>" in client.get("/").text
