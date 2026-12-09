"""Phone as the mirror's camera: consent gating, token, frame flow, the LAN-port guard, certificate; noise filter."""

import pytest

from fashion_nlu.api import phone
from fashion_nlu.api.service import FashionAssistant
from fashion_nlu.models.rules import RuleBasedNLU
from fashion_nlu.speech.stt import Transcript


def test_frames_are_kept_only_while_the_mirror_is_live(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(phone.time, "monotonic", lambda: now[0])
    link = phone.PhoneLink()
    assert link.put(b"f1") is False and link.frame is None          # no consent yet: dropped
    link.set_enabled(True)
    assert link.put(b"f2") is True and link.get(0) == (1, b"f2")
    assert link.get(1) == (1, None)                                   # nothing newer
    now[0] += phone.VIEWER_TIMEOUT_S + 1                              # mirror page closed: stop accepting
    assert link.put(b"f3") is False and link.frame is None
    link.get(0)                                                       # page back (its poll is the heartbeat)
    assert link.put(b"f4") is True
    link.set_enabled(False)                                           # camera off clears the last frame
    assert link.frame is None and link.put(b"f5") is False
    assert link.check(link.token) and not link.check("guess") and not link.check(None)


@pytest.fixture()
def client(monkeypatch):
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    import fashion_nlu.api.app as app_module
    a = FashionAssistant(RuleBasedNLU())
    monkeypatch.setattr(app_module, "assistant", lambda: a)
    monkeypatch.setattr(phone, "LINK", phone.PhoneLink())
    monkeypatch.setattr(phone, "CONFIG", phone._Config())
    app_module.app.dependency_overrides[app_module.require_local] = lambda: None
    yield TestClient(app_module.app), app_module
    app_module.app.dependency_overrides.clear()


def test_phone_to_mirror_frame_flow(client):
    c, _ = client
    tok = {"X-Phone-Token": phone.LINK.token, "Content-Type": "image/jpeg"}
    assert c.get("/phone").status_code == 200 and "Mirror camera" in c.get("/phone").text
    assert c.post("/phone/frame", content=b"x", headers={"X-Phone-Token": "nope"}).status_code == 403
    assert c.get("/phone/state", params={"t": "nope"}).status_code == 403
    assert c.post("/phone/frame", content=b"jpeg1", headers=tok).json() == {"live": False}   # mirror camera off
    assert c.get("/camera/frame").status_code == 204
    assert c.post("/camera/enable", json={"on": True}).json() == {"enabled": True}
    assert c.get("/phone/state", params={"t": phone.LINK.token}).json() == {"live": True}
    assert c.post("/phone/frame", content=b"jpeg2", headers=tok).json() == {"live": True}
    r = c.get("/camera/frame", params={"after": 0})
    assert r.status_code == 200 and r.content == b"jpeg2" and r.headers["X-Frame-Seq"] == "1"
    assert c.get("/camera/frame", params={"after": 1}).status_code == 204
    c.post("/camera/enable", json={"on": False})
    assert c.post("/phone/frame", content=b"jpeg3", headers=tok).json() == {"live": False}
    assert c.post("/phone/frame", content=b"x" * (phone.MAX_FRAME_BYTES + 1), headers=tok).status_code == 413


def test_camera_link_and_qr(client):
    c, _ = client
    j = c.get("/camera/link").json()
    assert j["available"] is False and "run_mirror.py" in j["hint"]
    phone.configure(8443, "192.168.1.5")
    j = c.get("/camera/link").json()
    assert j["url"] == f"https://192.168.1.5:8443/phone?t={phone.LINK.token}"
    if j["qr_svg"] is not None:
        assert j["qr_svg"].lstrip().startswith("<svg")


def test_camera_controls_are_for_the_mirror_computer_only(client):
    c, app_module = client
    app_module.app.dependency_overrides.clear()  # the test client is not a loopback address
    assert c.post("/camera/enable", json={"on": True}).status_code == 403
    assert c.get("/camera/frame").status_code == 403 and c.get("/camera/link").status_code == 403


def test_phone_port_serves_only_the_phone_page(client):
    c, _ = client
    phone.configure(80, "192.168.1.5")  # the test client talks to port 80: pretend it is the phone's port
    assert c.get("/phone").status_code == 200
    assert c.get("/health").status_code == 404 and c.get("/").status_code == 404
    assert c.post("/dialogue/turn", json={"text": "hi"}).status_code == 404
    assert c.get("/camera/frame").status_code == 404


def test_certificate_covers_this_computers_addresses(tmp_path):
    pytest.importorskip("cryptography")
    from cryptography import x509
    cert, key = phone.ensure_certificate(tmp_path, ["127.0.0.1", "192.168.1.5"])
    first = cert.read_bytes()
    san = x509.load_pem_x509_certificate(first).extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    assert {str(i) for i in san.get_values_for_type(x509.IPAddress)} == {"127.0.0.1", "192.168.1.5"}
    assert phone.ensure_certificate(tmp_path, ["192.168.1.5"])[0].read_bytes() == first   # still valid: reused
    assert phone.ensure_certificate(tmp_path, ["10.0.0.7"])[0].read_bytes() != first      # new Wi-Fi: renewed


@pytest.mark.parametrize("text,nsp,noise", [
    ("Show me black jeans under 800 pounds.", 0.05, False),
    ("", 1.0, True),
    ("Thank you.", 0.1, True),
    ("try the second one", 0.9, True),
])
def test_hands_free_noise_filter(text, nsp, noise):
    assert Transcript(text, 1.0, 10.0, "t", no_speech_prob=nsp).likely_noise is noise
