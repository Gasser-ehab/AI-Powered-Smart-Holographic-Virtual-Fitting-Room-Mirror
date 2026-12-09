"""Local speech-to-text for voice commands (demo integration layer), using faster-whisper on the CPU.

Privacy: audio is decoded from memory (no file is written), transcribed on this machine and discarded; only the
text is returned. The caller must have the user's consent before sending audio (the API enforces a consent flag).
Nothing about the speaker is inferred: the model returns words only.

The transcript feeds the same NLU and dialogue manager as typed text. Speech errors are NOT evaluated in the paper
(no consented recording set yet); see documentation/demo_integration.md.
"""

from __future__ import annotations

import io
import os
import threading
import time
from dataclasses import dataclass
from typing import Optional

MODEL_NAME = os.environ.get("FASHION_STT_MODEL", "base.en")
# Domain vocabulary as a decoding prompt: helps spell garment names and sizes; it does not change the words heard.
DOMAIN_PROMPT = ("Fitting room mirror. Show me black jeans under 800 pounds. Try the second one. In size XL. "
                 "Something cheaper. What goes with it? T-shirt, hoodie, sweatshirt, blazer, sneakers, sandals.")
MAX_SECONDS = 30.0


@dataclass(frozen=True)
class Transcript:
    text: str
    duration_s: float
    processing_ms: float
    model: str


class Transcriber:
    """Lazily loads the Whisper model once; thread-safe (one transcription at a time on the CPU)."""

    def __init__(self, model_name: str = MODEL_NAME, device: str = "cpu", compute_type: str = "int8") -> None:
        self.model_name, self.device, self.compute_type = model_name, device, compute_type
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        if self._model is None:
            from faster_whisper import WhisperModel  # optional dependency (requirements-demo.txt)
            self._model = WhisperModel(self.model_name, device=self.device, compute_type=self.compute_type)
        return self._model

    def warm(self) -> None:
        """Load Whisper and the voice-activity model (about 9 s on first use) and run one second of silence through
        both, so the first real command is not slow."""
        import numpy as np
        from faster_whisper.vad import VadOptions, get_speech_timestamps
        silence = np.zeros(16000, dtype=np.float32)
        with self._lock:
            get_speech_timestamps(silence, VadOptions())
            segments, _ = self._load().transcribe(silence, language="en", beam_size=1)
            list(segments)

    def transcribe(self, audio: bytes, prompt: Optional[str] = DOMAIN_PROMPT) -> Transcript:
        if not audio:
            raise ValueError("empty audio")
        t0 = time.perf_counter()
        with self._lock:
            model = self._load()
            segments, info = model.transcribe(io.BytesIO(audio), language="en", beam_size=5, vad_filter=True,
                                              initial_prompt=prompt, condition_on_previous_text=False)
            if info.duration > MAX_SECONDS:
                raise ValueError(f"audio longer than {MAX_SECONDS:.0f} s")
            text = " ".join(s.text.strip() for s in segments).strip()
        return Transcript(text=text, duration_s=round(float(info.duration), 2),
                          processing_ms=round((time.perf_counter() - t0) * 1000, 1), model=self.model_name)
