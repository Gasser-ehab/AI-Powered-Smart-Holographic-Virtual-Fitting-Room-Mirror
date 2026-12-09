r"""GPU try-on service (separate process, GPU environment). Run:

    .venv-tryon\Scripts\python -m uvicorn fashion_nlu.tryon.server:app --port 8001

The main API (port 8000) forwards try-on requests here; the browser never talks to this service directly.
Images are processed in memory and never written to disk. The models load in a background thread at start-up
(about 1 minute); /health reports when the service is ready.
"""

from __future__ import annotations

import io
import os
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import Response
from PIL import Image, UnidentifiedImageError

_state: dict = {"engine": None, "error": None}
MAX_BYTES = 12 * 1024 * 1024


def _load() -> None:
    try:
        from fashion_nlu.tryon.engine import TryOnEngine
        _state["engine"] = TryOnEngine(steps=int(os.environ.get("FASHION_TRYON_STEPS", "20")))
    except Exception as e:  # reported by /health; the main app then shows try-on as unavailable
        _state["error"] = f"{type(e).__name__}: {e}"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    threading.Thread(target=_load, daemon=True).start()
    yield


app = FastAPI(title="Fashion try-on (GPU)", version="0.1.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    eng = _state["engine"]
    info = {"ready": eng is not None, "error": _state["error"]}
    if eng is not None:
        import torch
        info.update(device=torch.cuda.get_device_name(0), dtype=str(eng.dtype).replace("torch.", ""),
                    steps=eng.steps, load_s=eng.load_s)
    return info


@app.get("/progress")
def progress() -> dict:
    """What the GPU is doing now: stage (idle | outline | drawing | checking), denoising step and total."""
    import time
    eng = _state["engine"]
    if eng is None:
        return {"stage": "loading", "step": 0, "total": 0, "elapsed_s": 0.0, "drawing_s": 0.0}
    p = dict(eng.progress)
    now = time.time()
    return {"stage": p["stage"], "step": p["step"], "total": p["total"],
            "elapsed_s": round(now - p["t0"], 2) if p["t0"] else 0.0,
            "drawing_s": round(now - p["draw_t0"], 2) if p["draw_t0"] and p["stage"] == "drawing" else 0.0}


def _image(data: bytes, what: str) -> Image.Image:
    if len(data) > MAX_BYTES:
        raise HTTPException(413, f"{what} image is larger than 12 MB")
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
        return img
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, f"{what} is not a readable image")


@app.post("/tryon")
def tryon(person: UploadFile = File(...), garment: UploadFile = File(...), cloth_type: str = Form(...),
          steps: int = Form(0), seed: int = Form(42)) -> Response:
    eng = _state["engine"]
    if eng is None:
        raise HTTPException(503, _state["error"] or "try-on models are still loading")
    if cloth_type not in ("upper", "lower", "overall"):
        raise HTTPException(400, "cloth_type must be upper, lower or overall")
    p, g = _image(person.file.read(), "person"), _image(garment.file.read(), "garment")
    res = eng(p, g, cloth_type, steps=max(10, min(steps, 50)) if steps else None, seed=seed)
    if res.blocked or res.image is None:
        raise HTTPException(422, "the safety filter blocked this image; please use a fully clothed photo")
    buf = io.BytesIO()
    res.image.save(buf, format="JPEG", quality=92)
    return Response(buf.getvalue(), media_type="image/jpeg", headers={"X-Processing-Ms": str(res.ms)})
