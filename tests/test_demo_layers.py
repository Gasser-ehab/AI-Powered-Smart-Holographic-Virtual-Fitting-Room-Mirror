"""Demo integration layers: garment images, voice/photo consent gates, the try-on proxy and the try-on mask.

No model weights are needed: speech and the GPU try-on service are replaced by fakes, and the mask logic is tested
on a synthetic label map.
"""

import io

import numpy as np
import pytest
from PIL import Image

from fashion_nlu.api.service import FashionAssistant
from fashion_nlu.dialogue.catalog import load_catalog
from fashion_nlu.models.rules import RuleBasedNLU
from fashion_nlu.paths import PROJECT_ROOT
from fashion_nlu.visual.garments import H, W, cloth_type, render, render_png

CATALOG = load_catalog(PROJECT_ROOT / "data" / "catalog" / "catalog_v1.json")
BY_CAT = {}
for _it in CATALOG:
    BY_CAT.setdefault(_it.category, _it)


def test_every_category_renders_a_garment_on_white():
    for cat, item in BY_CAT.items():
        img = render(item)
        assert img.size == (W, H) == (768, 1024)
        assert img.getpixel((2, 2)) == (255, 255, 255), cat  # white background, as try-on models expect
        arr = np.asarray(img)
        assert (arr.min(axis=2) < 235).mean() > 0.02, cat     # something was drawn
    assert render_png(BY_CAT["shirt"]) == render_png(BY_CAT["shirt"])  # deterministic


def test_cloth_type_covers_clothing_only():
    assert cloth_type("t-shirt") == cloth_type("blazer") == "upper"
    assert cloth_type("jeans") == cloth_type("skirt") == "lower"
    assert cloth_type("dress") == cloth_type("suit") == "overall"
    assert cloth_type("sneakers") is None and cloth_type("hat") is None


@pytest.fixture()
def client(monkeypatch):
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    import fashion_nlu.api.app as app_module
    a = FashionAssistant(RuleBasedNLU())
    monkeypatch.setattr(app_module, "assistant", lambda: a)
    monkeypatch.setattr(app_module, "TRYON_URL", "http://127.0.0.1:9")  # nothing listens here
    return TestClient(app_module.app), app_module


def test_pages_catalog_and_garment_images(client):
    c, app_module = client
    assert "mirror" in c.get("/").text.lower() and "<title>" in c.get("/text").text
    item = BY_CAT["dress"]
    assert c.get(f"/catalog/{item.id}").json()["category"] == "dress"
    r = c.get(f"/garment/{item.id}.png")
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    assert Image.open(io.BytesIO(r.content)).size == (768, 1024)
    assert c.get("/garment/NOPE.png").status_code == 404
    assert c.get("/static/vendor/three.module.min.js").status_code == 200


def test_voice_needs_consent_and_reports_missing_model(client, monkeypatch):
    c, app_module = client
    files = {"audio": ("v.webm", b"fake", "audio/webm")}
    assert c.post("/speech/transcribe", files=files, data={"consent": "false"}).status_code == 403
    monkeypatch.setattr(app_module, "transcriber", lambda: None)
    assert c.post("/speech/transcribe", files=files, data={"consent": "true"}).status_code == 503

    class FakeT:
        def transcribe(self, audio):
            from fashion_nlu.speech.stt import Transcript
            assert audio == b"fake"
            return Transcript("try the second one", 1.2, 80.0, "fake")
    monkeypatch.setattr(app_module, "transcriber", lambda: FakeT())
    r = c.post("/speech/transcribe", files=files, data={"consent": "true"})
    assert r.status_code == 200 and r.json()["text"] == "try the second one"


def test_tryon_gates_and_proxy(client, monkeypatch):
    c, app_module = client
    photo = io.BytesIO()
    Image.new("RGB", (60, 80), (90, 90, 90)).save(photo, format="JPEG")
    files = {"photo": ("p.jpg", photo.getvalue(), "image/jpeg")}
    shirt, hat = BY_CAT["shirt"], BY_CAT["hat"]
    assert c.post("/tryon", files=files, data={"item_id": shirt.id, "consent": "false"}).status_code == 403
    assert c.post("/tryon", files=files, data={"item_id": hat.id, "consent": "true"}).status_code == 400
    assert c.post("/tryon", files=files, data={"item_id": "NOPE", "consent": "true"}).status_code == 404
    assert c.post("/tryon", files=files, data={"item_id": shirt.id, "consent": "true"}).status_code == 503  # no service
    assert c.get("/tryon/status").json()["available"] is False

    import httpx
    sent = {}

    def fake_post(url, files, data, timeout):
        sent.update(url=url, cloth_type=data["cloth_type"], garment=files["garment"][1][:8])
        return httpx.Response(200, content=b"\xff\xd8jpeg", headers={"X-Processing-Ms": "1234"})
    monkeypatch.setattr(httpx, "post", fake_post)
    r = c.post("/tryon", files=files, data={"item_id": shirt.id, "consent": "true"})
    assert r.status_code == 200
    j = r.json()
    assert j["image"].startswith("data:image/jpeg;base64,") and j["cloth_type"] == "upper"
    assert "not guarantee fit" in j["notice"] and j["processing_ms"] == 1234.0
    assert sent["url"].endswith("/tryon") and sent["cloth_type"] == "upper" and sent["garment"].startswith(b"\x89PNG")


def test_tryon_mask_covers_garment_and_reach_but_protects_face_and_other_clothes():
    pytest.importorskip("torch")
    from fashion_nlu.tryon import engine as E
    parse = np.zeros((200, 120), dtype=np.int64)
    parse[10:30, 45:75] = E.FACE
    parse[30:100, 35:85] = E.UPPER
    parse[35:110, 20:35] = E.LARM
    parse[35:110, 85:100] = E.RARM
    parse[100:190, 35:85] = E.PANTS
    m = E.agnostic_mask(parse, "upper")
    assert m[60, 60] and m[70, 25] and m[70, 92]           # shirt and both arms
    assert not m[20, 60] and not m[150, 60]                 # face and trousers kept
    low = E.agnostic_mask(parse, "lower")
    assert low[150, 60] and not low[60, 60] and not low[20, 60]


def test_tryon_progress_is_forwarded_and_degrades_quietly(client, monkeypatch):
    c, _ = client
    assert c.get("/tryon/progress").json()["stage"] == "unavailable"  # no GPU service
    import httpx
    monkeypatch.setattr(httpx, "get", lambda url, timeout: httpx.Response(200, json={"stage": "drawing", "step": 7, "total": 20}))
    assert c.get("/tryon/progress").json() == {"stage": "drawing", "step": 7, "total": 20}


def test_engine_counts_denoising_steps_without_changing_the_scheduler():
    pytest.importorskip("torch")
    import inspect
    import threading

    import numpy as np

    from fashion_nlu.tryon import engine as E
    from fashion_nlu.tryon import server

    seen = []

    class Scheduler:
        def step(self, model_output, timestep, sample, eta=0.0, generator=None):
            return sample

    class Pipe:  # stands in for CatVTON: checks the step signature, then denoises
        def __init__(self):
            self.noise_scheduler = Scheduler()

        def __call__(self, num_inference_steps, **kw):
            assert "eta" in inspect.signature(self.noise_scheduler.step).parameters  # CatVTON's own check
            for _ in range(num_inference_steps):
                self.noise_scheduler.step(None, 0, None)
                seen.append(eng.progress["step"])
            return [Image.new("RGB", E.SIZE)]

    eng = E.TryOnEngine.__new__(E.TryOnEngine)
    eng.steps, eng.device, eng._lock, eng.pipe = 20, "cpu", threading.Lock(), Pipe()
    eng.progress = {"stage": "idle", "step": 0, "total": 0, "t0": 0.0, "draw_t0": 0.0}
    eng.parse = lambda person: np.zeros(person.size[::-1], dtype=np.int64)
    eng._unsafe = lambda image: False
    res = eng(Image.new("RGB", (300, 400)), Image.new("RGB", (300, 400)), "upper", steps=12)
    assert res.image is not None and seen == list(range(1, 13))
    assert eng.progress["total"] == 12 and eng.progress["stage"] == "idle"
    assert "step" not in eng.pipe.noise_scheduler.__dict__  # the scheduler is left as it was
    server._state["engine"] = eng
    try:
        assert server.progress()["stage"] == "idle" and server.progress()["step"] == 12
    finally:
        server._state["engine"] = None
