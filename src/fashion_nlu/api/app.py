r"""FastAPI app (Stage 7). Run:

    .venv\Scripts\python -m uvicorn fashion_nlu.api.app:app --port 8000

Then open http://localhost:8000 for the text chat demo (also the manual, non-voice alternative).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from fashion_nlu.api.service import FashionAssistant
from fashion_nlu.schema.records import NLUResult

app = FastAPI(title="Fashion NLU", version="0.1.0",
              description="Context-aware conversational NLU for a virtual fitting-room mirror (research prototype).")


class TextIn(BaseModel):
    text: str = Field(min_length=1, max_length=500)
    session_id: str = Field(default="default", max_length=64, pattern=r"^[A-Za-z0-9_-]+$")


class SessionIn(BaseModel):
    session_id: str = Field(default="default", max_length=64, pattern=r"^[A-Za-z0-9_-]+$")


@lru_cache(maxsize=1)
def assistant() -> FashionAssistant:
    return FashionAssistant()


@app.get("/health")
def health() -> dict:
    a = assistant()
    return {"status": "ok", "model": getattr(a.model, "name", type(a.model).__name__), "catalog_items": len(a.dm.items)}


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


@app.get("/", response_class=HTMLResponse)
def chat_page() -> str:
    return (Path(__file__).parent / "chat.html").read_text(encoding="utf-8")
