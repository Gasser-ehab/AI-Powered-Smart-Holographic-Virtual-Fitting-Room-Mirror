"""Photo virtual try-on with CatVTON (demo integration layer; runs in the GPU environment `.venv-tryon`).

Pipeline: person photo -> clothing mask (SegFormer human parsing, ATR labels) -> CatVTON diffusion inpainting
conditioned on the garment image -> safety check -> image. Nothing is written to disk.

Third-party parts (downloaded by scripts/setup_demo_models.py, not redistributed here):
  - CatVTON pipeline code + attention weights (Chong et al., ICLR 2025), CC BY-NC-SA 4.0 (non-commercial)
  - Stable Diffusion 1.5 inpainting UNet + safety checker, CreativeML OpenRAIL-M; VAE sd-vae-ft-mse, MIT
  - SegFormer-B2 clothes parser (mattmdjaga/segformer_b2_clothes), trained on ATR (research use)
Our own code: the fp16 loader, the SegFormer-based mask (CatVTON's own masker needs DensePose/detectron2, which
does not install on Windows) and the service wrapper.

The output is an illustration of a garment on a photo. It is NOT a fit or size prediction.
"""

from __future__ import annotations

import functools
import os
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image, ImageFilter, ImageOps

ROOT = Path(__file__).resolve().parents[3]
CATVTON_CODE = ROOT / "artifacts" / "third_party" / "catvton"
BASE_MODEL = "stable-diffusion-v1-5/stable-diffusion-inpainting"
VAE_MODEL = "stabilityai/sd-vae-ft-mse"
ATTN_REPO, ATTN_VERSION = "zhengchong/CatVTON", "mix-48k-1024"
PARSER_MODEL = "mattmdjaga/segformer_b2_clothes"
SIZE = (768, 1024)  # (width, height), CatVTON's training resolution for the "mix" weights

# ATR labels of the SegFormer parser (same label set as CatVTON's ATR mapping).
BG, HAT, HAIR, SUNGLASSES, UPPER, SKIRT, PANTS, DRESS, BELT, LSHOE, RSHOE, FACE, LLEG, RLEG, LARM, RARM, BAG, SCARF = range(18)
GARMENT = {"upper": {UPPER, DRESS, SCARF}, "lower": {SKIRT, PANTS, DRESS, BELT},
           "overall": {UPPER, SKIRT, PANTS, DRESS, BELT, SCARF}}
REACH = {"upper": {LARM, RARM}, "lower": {LLEG, RLEG}, "overall": {LARM, RARM, LLEG, RLEG}}  # body parts a garment may cover
PROTECT = {  # never repainted
    "upper": {FACE, HAIR, HAT, SUNGLASSES, BAG, LSHOE, RSHOE, PANTS, SKIRT, LLEG, RLEG},
    "lower": {FACE, HAIR, HAT, SUNGLASSES, BAG, LSHOE, RSHOE, UPPER, LARM, RARM},
    "overall": {FACE, HAIR, HAT, SUNGLASSES, BAG, LSHOE, RSHOE},
}


def _convex_hull_mask(mask: np.ndarray) -> np.ndarray:
    """Filled convex hull of a boolean mask (monotone chain over boundary pixels; no OpenCV dependency)."""
    step = 4  # a 4-pixel grid is precise enough for a repaint region and keeps this fast
    ys, xs = np.nonzero(mask[::step, ::step])
    if len(xs) < 3:
        return mask.copy()
    pts = sorted(set(zip((xs * step).tolist(), (ys * step).tolist())))

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    hull = lower[:-1] + upper[:-1]
    from PIL import ImageDraw
    img = Image.new("L", (mask.shape[1], mask.shape[0]), 0)
    ImageDraw.Draw(img).polygon(hull, fill=255)
    return np.array(img) > 0


def _dilate(mask: np.ndarray, px: int) -> np.ndarray:
    if px <= 0:
        return mask
    img = Image.fromarray(mask.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(2 * px + 1))
    return np.array(img) > 0


def agnostic_mask(parse: np.ndarray, cloth_type: str) -> np.ndarray:
    """Region to repaint for a garment of `cloth_type`, from an ATR label map (H x W)."""
    isin = lambda labels: np.isin(parse, list(labels))  # noqa: E731
    garment, reach = isin(GARMENT[cloth_type]), isin(REACH[cloth_type])
    region = _convex_hull_mask(garment | reach) if (garment | reach).any() else garment
    region = _dilate(region, 12)
    protect = isin(PROTECT[cloth_type])
    protect = _dilate(protect & isin({FACE, HAIR, HAT, SUNGLASSES}), 4) | protect  # keep the head crisp
    region &= ~protect
    region |= garment & ~isin({FACE, HAIR})
    return region


def resize_crop(img: Image.Image, size: tuple[int, int] = SIZE) -> Image.Image:
    """Centre-crop to 3:4 and resize (the person photo)."""
    return ImageOps.fit(img, size, method=Image.LANCZOS, centering=(0.5, 0.4))


@dataclass
class TryOnResult:
    image: Optional[Image.Image]
    mask: Image.Image
    ms: float
    blocked: bool


class TryOnEngine:
    def __init__(self, device: str = "cuda", steps: int = 20, safety_check: bool = True) -> None:
        if not torch.cuda.is_available() and device == "cuda":
            raise RuntimeError("CUDA is not available: photo try-on needs the GPU environment (.venv-tryon)")
        if not (CATVTON_CODE / "model" / "pipeline.py").exists():
            raise RuntimeError("CatVTON code missing: run scripts/setup_demo_models.py")
        self.device, self.steps = device, steps
        # What the GPU is doing now, for the page's progress display (one generation at a time, so one record).
        self.progress: dict = {"stage": "idle", "step": 0, "total": 0, "t0": 0.0, "draw_t0": 0.0}
        self.dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self._lock = threading.Lock()
        t0 = time.perf_counter()
        self._load_parser()
        self._load_pipeline(safety_check)
        self.load_s = round(time.perf_counter() - t0, 1)

    # ---------------------------------------------------------------- models
    def _load_parser(self) -> None:
        from transformers import AutoModelForSemanticSegmentation, SegformerImageProcessor
        self.processor = SegformerImageProcessor.from_pretrained(PARSER_MODEL)
        self.parser = AutoModelForSemanticSegmentation.from_pretrained(PARSER_MODEL).to(self.device).eval()

    def _load_pipeline(self, safety_check: bool) -> None:
        sys.path.insert(0, str(CATVTON_CODE))
        from accelerate import load_checkpoint_in_model
        from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
        from huggingface_hub import snapshot_download
        from model.attn_processor import SkipAttnProcessor  # type: ignore  # CatVTON code
        from model.pipeline import CatVTONPipeline  # type: ignore
        from model.utils import get_trainable_module, init_adapter  # type: ignore

        pipe = CatVTONPipeline.__new__(CatVTONPipeline)  # CatVTON's __init__ loads fp32 .bin weights; load fp16 ourselves
        pipe.device, pipe.weight_dtype, pipe.skip_safety_check = self.device, self.dtype, True
        pipe.noise_scheduler = DDIMScheduler.from_pretrained(BASE_MODEL, subfolder="scheduler")
        pipe.vae = AutoencoderKL.from_pretrained(VAE_MODEL).to(self.device, dtype=self.dtype)
        pipe.unet = UNet2DConditionModel.from_pretrained(BASE_MODEL, subfolder="unet", variant="fp16").to(
            self.device, dtype=self.dtype)
        init_adapter(pipe.unet, cross_attn_cls=SkipAttnProcessor)  # CatVTON: no text, no cross-attention
        pipe.attn_modules = get_trainable_module(pipe.unet, "attention")
        attn_dir = snapshot_download(ATTN_REPO, allow_patterns=[f"{ATTN_VERSION}/attention/*"])
        load_checkpoint_in_model(pipe.attn_modules, os.path.join(attn_dir, ATTN_VERSION, "attention"))
        self.pipe = pipe
        self.safety = None
        if safety_check:
            from diffusers.pipelines.stable_diffusion.safety_checker import StableDiffusionSafetyChecker
            from transformers import CLIPImageProcessor
            self.safety_fe = CLIPImageProcessor.from_pretrained(BASE_MODEL, subfolder="feature_extractor")
            self.safety = StableDiffusionSafetyChecker.from_pretrained(
                BASE_MODEL, subfolder="safety_checker", variant="fp16").to(self.device, dtype=self.dtype)

    # ---------------------------------------------------------------- inference
    @torch.no_grad()
    def parse(self, person: Image.Image) -> np.ndarray:
        inputs = self.processor(images=person, return_tensors="pt").to(self.device)
        logits = self.parser(**inputs).logits
        up = torch.nn.functional.interpolate(logits, size=person.size[::-1], mode="bilinear", align_corners=False)
        return up.argmax(dim=1)[0].cpu().numpy()

    @torch.no_grad()
    def _unsafe(self, image: Image.Image) -> bool:
        if self.safety is None:
            return False
        clip_in = self.safety_fe(image, return_tensors="pt").pixel_values.to(self.device, dtype=self.dtype)
        _, flags = self.safety(images=np.array(image)[None], clip_input=clip_in)
        return bool(flags[0])

    def __call__(self, person: Image.Image, garment: Image.Image, cloth_type: str,
                 steps: Optional[int] = None, seed: int = 42) -> TryOnResult:
        if cloth_type not in GARMENT:
            raise ValueError(f"cloth_type must be one of {sorted(GARMENT)}")
        person = resize_crop(ImageOps.exif_transpose(person).convert("RGB"))
        garment = ImageOps.pad(garment.convert("RGB"), SIZE, color=(255, 255, 255))
        n = steps or self.steps
        with self._lock:  # one generation at a time on an 8 GB GPU
            t0 = time.perf_counter()
            prog = self.progress
            prog.update(stage="outline", step=0, total=n, t0=time.time(), draw_t0=0.0)
            sched = self.pipe.noise_scheduler
            original_step = sched.step

            @functools.wraps(original_step)  # keeps the signature: CatVTON inspects it for eta/generator
            def counted_step(*args, **kwargs):  # CatVTON's loop has no callback: count scheduler steps instead
                prog["step"] += 1
                return original_step(*args, **kwargs)
            try:
                mask = Image.fromarray(agnostic_mask(self.parse(person), cloth_type).astype(np.uint8) * 255)
                if self._unsafe(person):
                    return TryOnResult(None, mask, round((time.perf_counter() - t0) * 1000, 1), True)
                gen = torch.Generator(device=self.device).manual_seed(seed)
                prog.update(stage="drawing", draw_t0=time.time())
                sched.step = counted_step
                out = self.pipe(image=person, condition_image=garment, mask=mask,
                                num_inference_steps=n, guidance_scale=2.5,
                                height=SIZE[1], width=SIZE[0], generator=gen)[0]
                prog["stage"] = "checking"
                blocked = self._unsafe(out)
                return TryOnResult(None if blocked else out, mask, round((time.perf_counter() - t0) * 1000, 1), blocked)
            finally:
                if "step" in sched.__dict__:
                    del sched.step  # back to the class method
                prog["stage"] = "idle"
