r"""Download the third-party models and code used by the demo's integration layers (not by the NLU experiments).

    .venv\Scripts\python scripts\setup_demo_models.py [--skip-tryon] [--skip-speech]

Everything goes to the Hugging Face cache or to artifacts/third_party/ (git-ignored). Nothing here is redistributed
by this repository. Licences (check before any use beyond non-commercial research):
  - CatVTON code and weights (zhengchong/CatVTON, Space zhengchong/CatVTON): CC BY-NC-SA 4.0
  - Stable Diffusion 1.5 inpainting (stable-diffusion-v1-5/stable-diffusion-inpainting): CreativeML OpenRAIL-M
  - sd-vae-ft-mse (stabilityai/sd-vae-ft-mse): MIT
  - SegFormer clothes parser (mattmdjaga/segformer_b2_clothes): licence "other"; trained on the ATR human-parsing
    dataset, which is released for research use
  - faster-whisper base.en (Systran/faster-whisper-base.en): MIT (Whisper weights: MIT)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

ROOT = Path(__file__).resolve().parents[1]
CATVTON_CODE = ROOT / "artifacts" / "third_party" / "catvton"
# Only the files the inference pipeline needs (no DensePose/SCHP: we build the mask with SegFormer instead).
CATVTON_FILES = ["model/pipeline.py", "model/attn_processor.py", "model/utils.py", "utils.py"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-tryon", action="store_true")
    ap.add_argument("--skip-speech", action="store_true")
    a = ap.parse_args(argv)

    if not a.skip_speech:
        p = snapshot_download("Systran/faster-whisper-base.en")
        print("speech model:", p, flush=True)

    if not a.skip_tryon:
        for f in CATVTON_FILES:
            hf_hub_download("zhengchong/CatVTON", f, repo_type="space", local_dir=CATVTON_CODE)
        print("CatVTON code:", CATVTON_CODE, flush=True)
        p = snapshot_download("mattmdjaga/segformer_b2_clothes",
                              allow_patterns=["config.json", "preprocessor_config.json", "model.safetensors"])
        print("clothes parser:", p, flush=True)
        p = snapshot_download("stabilityai/sd-vae-ft-mse",
                              allow_patterns=["config.json", "diffusion_pytorch_model.safetensors"])
        print("VAE:", p, flush=True)
        p = snapshot_download("zhengchong/CatVTON", allow_patterns=["mix-48k-1024/attention/*"])
        print("CatVTON attention weights:", p, flush=True)
        p = snapshot_download("stable-diffusion-v1-5/stable-diffusion-inpainting",
                              allow_patterns=["model_index.json", "scheduler/*", "unet/config.json",
                                              "unet/diffusion_pytorch_model.fp16.safetensors",
                                              "feature_extractor/*", "safety_checker/config.json",
                                              "safety_checker/model.fp16.safetensors"])
        print("SD 1.5 inpainting (UNet, scheduler, safety checker):", p, flush=True)
    print("done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
