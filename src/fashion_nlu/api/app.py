r"""FastAPI app (Stage 7 + demo integration layers). Run:

    .venv\Scripts\python -m uvicorn fashion_nlu.api.app:app --port 8000

Then open http://localhost:8000 for the smart-mirror demo (3D hologram avatar, voice input, photo try-on) or
http://localhost:8000/text for the plain text chat (the minimal manual, non-voice alternative).

With a phone as the mirror's camera, start both servers with `scripts/run_mirror.py` instead: it adds an HTTPS port
on the local network that serves only the phone's camera page (see fashion_nlu/api/phone.py).

Voice input needs `faster-whisper` (requirements-demo.txt). Photo try-on needs the separate GPU service
(`fashion_nlu.tryon.server`, port 8001, env FASHION_TRYON_URL); without it the mirror still works with the avatar.
Privacy: audio and photos are processed in memory, never written to disk, and only with the user's consent flag.
"""

from __future__ import annotations

import base64
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from fashion_nlu.api import phone
from fashion_nlu.api.service import TRY_ON_NOTICE, FashionAssistant
from fashion_nlu.schema.records import NLUResult

HERE = Path(__file__).parent
TRYON_URL = os.environ.get("FASHION_TRYON_URL", "http://127.0.0.1:8001")
MAX_AUDIO_BYTES = 5 * 1024 * 1024
MAX_PHOTO_BYTES = 12 * 1024 * 1024


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if os.environ.get("FASHION_WARMUP", "1") == "1":  # load models in the background so the first request is fast
        threading.Thread(target=_warm_up, daemon=True).start()
    yield


app = FastAPI(title="Fashion NLU", version="0.2.0", lifespan=lifespan,
              description="Context-aware conversational NLU for a virtual fitting-room mirror (research prototype).")
app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")


@app.middleware("http")
async def phone_port_guard(request: Request, call_next):
    """The HTTPS port opened on the local network for the phone serves the phone's camera page and nothing else."""
    server = request.scope.get("server") or (None, None)
    if phone.CONFIG.port and server[1] == phone.CONFIG.port and not request.url.path.startswith("/phone"):
        return JSONResponse({"detail": "not found"}, status_code=404)
    return await call_next(request)


LOCAL_HOSTS = {"127.0.0.1", "::1", "localhost"}


def require_local(request: Request) -> None:
    """Mirror-side camera controls only for the mirror computer itself."""
    if request.client is None or request.client.host not in LOCAL_HOSTS:
        raise HTTPException(403, "only the mirror computer can control its camera")


class TextIn(BaseModel):
    text: str = Field(min_length=1, max_length=500)
    session_id: str = Field(default="default", max_length=64, pattern=r"^[A-Za-z0-9_-]+$")


class SessionIn(BaseModel):
    session_id: str = Field(default="default", max_length=64, pattern=r"^[A-Za-z0-9_-]+$")


_init_lock = threading.Lock()
_singletons: dict = {}


def assistant() -> FashionAssistant:
    """One assistant per process. Built under a lock: concurrent first requests (the page's status check and the
    first message) must not build two instances, or a session stored in the discarded one would be lost."""
    a = _singletons.get("assistant")
    if a is None:
        with _init_lock:
            a = _singletons.get("assistant")
            if a is None:
                a = _singletons["assistant"] = FashionAssistant()
    return a


def transcriber():
    """Speech-to-text, or None when faster-whisper is not installed (voice input is then disabled)."""
    if "transcriber" not in _singletons:
        with _init_lock:
            if "transcriber" not in _singletons:
                try:
                    import faster_whisper  # noqa: F401
                    from fashion_nlu.speech.stt import Transcriber
                    _singletons["transcriber"] = Transcriber()  # weights load lazily, under its own lock
                except ImportError:
                    _singletons["transcriber"] = None
    return _singletons["transcriber"]


def _warm_up() -> None:
    assistant()
    t = transcriber()
    if t is not None:
        try:
            t.warm()
        except Exception:
            pass


@app.get("/health")
def health() -> dict:
    a = assistant()
    return {"status": "ok", "model": getattr(a.model, "name", type(a.model).__name__), "catalog_items": len(a.dm.items),
            "speech": transcriber() is not None}


@app.post("/nlp/understand", response_model=NLUResult)
def understand(body: TextIn) -> NLUResult:
    return assistant().understand(body.text)


@app.post("/dialogue/turn")
def turn(body: TextIn) -> dict:
    return assistant().turn(body.session_id, body.text)


@app.post("/dialogue/undo")
def undo(body: SessionIn) -> dict:
    return assistant().undo(body.session_id)


@app.post("/dialogue/reset")
def reset(body: SessionIn) -> dict:
    assistant().reset(body.session_id)
    return {"status": "reset"}


# ---------------------------------------------------------------------- catalogue items and images (synthetic)
@app.get("/catalog/{item_id}")
def catalog_item(item_id: str) -> dict:
    from dataclasses import asdict
    item = assistant().dm.by_id.get(item_id)
    if item is None:
        raise HTTPException(404, "unknown item")
    return asdict(item)



@app.get("/garment/{item_id}.png")
def garment_image(item_id: str) -> Response:
    from fashion_nlu.visual.garments import render_png
    item = assistant().dm.by_id.get(item_id)
    if item is None:
        raise HTTPException(404, "unknown item")
    return Response(render_png(item), media_type="image/png", headers={"Cache-Control": "max-age=3600"})


# ---------------------------------------------------------------------- voice input
@app.post("/speech/transcribe")
def speech_transcribe(audio: UploadFile = File(...), consent: bool = Form(False)) -> dict:
    """Transcribe a short voice command. Requires consent=true; the audio is never stored."""
    if not consent:
        raise HTTPException(403, "voice input needs the user's consent")
    t = transcriber()
    if t is None:
        raise HTTPException(503, "voice input is not installed (pip install -r requirements-demo.txt)")
    data = audio.file.read(MAX_AUDIO_BYTES + 1)
    if len(data) > MAX_AUDIO_BYTES:
        raise HTTPException(413, "audio longer than allowed")
    try:
        r = t.transcribe(data)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception:
        raise HTTPException(400, "could not decode the audio")
    finally:
        del data
    return {"text": r.text, "duration_s": r.duration_s, "processing_ms": r.processing_ms, "model": r.model,
            "no_speech_prob": r.no_speech_prob, "likely_noise": r.likely_noise}


# ---------------------------------------------------------------------- photo try-on (proxy to the GPU service)
@app.get("/tryon/status")
def tryon_status() -> dict:
    import httpx
    try:
        info = httpx.get(f"{TRYON_URL}/health", timeout=2.0).json()
        return {"available": True, **info}
    except Exception:
        return {"available": False, "ready": False, "error": "try-on service is not running"}


@app.get("/tryon/progress")
def tryon_progress() -> dict:
    """The GPU's current stage and denoising step, polled by the page while a try-on is drawn."""
    import httpx
    try:
        return httpx.get(f"{TRYON_URL}/progress", timeout=1.0).json()
    except Exception:
        return {"stage": "unavailable", "step": 0, "total": 0, "elapsed_s": 0.0, "drawing_s": 0.0}


@app.post("/tryon")
def tryon(item_id: str = Form(...), consent: bool = Form(False), photo: UploadFile = File(...)) -> dict:
    """Render the catalogue item on the user's photo. Requires consent=true; the photo is never stored."""
    import httpx

    from fashion_nlu.visual.garments import cloth_type, render_png
    if not consent:
        raise HTTPException(403, "photo try-on needs the user's consent")
    item = assistant().dm.by_id.get(item_id)
    if item is None:
        raise HTTPException(404, "unknown item")
    kind = cloth_type(item.category)
    if kind is None:
        raise HTTPException(400, f"photo try-on covers clothing only; {item.category} is shown on the 3D avatar")
    data = photo.file.read(MAX_PHOTO_BYTES + 1)
    if len(data) > MAX_PHOTO_BYTES:
        raise HTTPException(413, "photo larger than 12 MB")
    try:
        r = httpx.post(f"{TRYON_URL}/tryon", timeout=300.0,
                       files={"person": ("person", data, photo.content_type or "image/jpeg"),
                              "garment": ("garment.png", render_png(item), "image/png")},
                       data={"cloth_type": kind})
    except httpx.HTTPError:
        raise HTTPException(503, "try-on service is not running")
    finally:
        del data
    if r.status_code != 200:
        detail = r.json().get("detail", "try-on failed") if r.headers.get("content-type", "").startswith(
            "application/json") else "try-on failed"
        raise HTTPException(r.status_code, detail)
    return {"image": "data:image/jpeg;base64," + base64.b64encode(r.content).decode(),
            "processing_ms": float(r.headers.get("X-Processing-Ms", "0")), "item_id": item_id, "cloth_type": kind,
            "notice": TRY_ON_NOTICE}


# ---------------------------------------------------------------------- phone = the mirror's camera
@app.get("/phone", response_class=HTMLResponse)
def phone_page() -> str:
    return (HERE / "phone.html").read_text(encoding="utf-8")


@app.post("/phone/frame")
async def phone_frame(request: Request) -> dict:
    """One JPEG frame from the phone (raw body, header X-Phone-Token). Dropped unless the mirror is live."""
    if not phone.LINK.check(request.headers.get("x-phone-token")):
        raise HTTPException(403, "wrong or missing token: scan the QR code on the mirror again")
    data = await request.body()
    if len(data) > phone.MAX_FRAME_BYTES:
        raise HTTPException(413, "frame too large")
    return {"live": phone.LINK.put(data)}


@app.get("/phone/state")
def phone_state(t: str = "") -> dict:
    if not phone.LINK.check(t):
        raise HTTPException(403, "wrong or missing token: scan the QR code on the mirror again")
    return {"live": phone.LINK.touch_phone()}


@app.get("/camera/link", dependencies=[Depends(require_local)])
def camera_link() -> dict:
    url = phone.phone_url()
    return {"available": url is not None, "url": url, "qr_svg": phone.qr_svg(url) if url else None,
            "enabled": phone.LINK.enabled, "phone_connected": phone.LINK.phone_connected(),
            "hint": None if url else "Start the mirror with scripts/run_mirror.py to connect a phone camera."}


class CameraIn(BaseModel):
    on: bool


@app.post("/camera/enable", dependencies=[Depends(require_local)])
def camera_enable(body: CameraIn) -> dict:
    """Set by the mirror page after the person agrees to the camera (on) or turns it off (frame cleared)."""
    phone.LINK.set_enabled(body.on)
    return {"enabled": phone.LINK.enabled}


@app.get("/camera/frame", dependencies=[Depends(require_local)])
def camera_frame(after: int = 0) -> Response:
    seq, data = phone.LINK.get(after)
    if data is None:
        return Response(status_code=204, headers={"X-Frame-Seq": str(seq)})
    return Response(data, media_type="image/jpeg", headers={"X-Frame-Seq": str(seq), "Cache-Control": "no-store"})


# ---------------------------------------------------------------------- pages
@app.get("/", response_class=HTMLResponse)
def mirror_page() -> str:
    return (HERE / "mirror.html").read_text(encoding="utf-8")


@app.get("/text", response_class=HTMLResponse)
def chat_page() -> str:
    return (HERE / "chat.html").read_text(encoding="utf-8")
