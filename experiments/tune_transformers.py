r"""Stage 4 step 1: choose the learning rate of each encoder on the VALIDATION split (one seed).

    .venv\Scripts\python experiments\tune_transformers.py configs\experiments\transformers.yaml
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from fashion_nlu.data.io import read_records
from fashion_nlu.models.joint_transformer import JointConfig, JointTransformerNLU
from fashion_nlu.paths import PROJECT_ROOT


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config", type=Path)
    cfg = yaml.safe_load(ap.parse_args().config.read_text(encoding="utf-8"))
    p = lambda rel: PROJECT_ROOT / rel  # noqa: E731
    train, val = read_records(p(cfg["data"]["train"])), read_records(p(cfg["data"]["validation"]))
    out = {"tuning_seed": cfg["tuning_seed"], "lr_grid": cfg["lr_grid"], "selection": "max best-epoch validation "
           "selection score = mean(intent macro-F1, slot F1); ties -> smaller lr", "encoders": {}}
    for name, pretrained in cfg["encoders"].items():
        runs = []
        for lr in cfg["lr_grid"]:
            jc = JointConfig(pretrained=pretrained, lr=lr, seed=cfg["tuning_seed"], **cfg["training"])
            m = JointTransformerNLU(name, jc).fit(train, val)
            best = max(jc.history, key=lambda h: h["val_selection_score"])
            runs.append({"lr": lr, "best_epoch": m.best_epoch, "best": best, "history": jc.history,
                         "train_seconds": m.train_seconds})
            print(f"{name} lr={lr:g}: best epoch {m.best_epoch}, val score {best['val_selection_score']:.4f} "
                  f"(intent mF1 {best['val_intent_macro_f1']:.4f}, slot F1 {best['val_slot_f1']:.4f}), "
                  f"{m.train_seconds:.0f}s", flush=True)
            del m
        chosen = max(runs, key=lambda r: (r["best"]["val_selection_score"], -r["lr"]))
        out["encoders"][name] = {"pretrained": pretrained, "chosen_lr": chosen["lr"], "runs": runs}
    dest = p(cfg["output_dir"]) / "tuning.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("chosen:", {k: v["chosen_lr"] for k, v in out["encoders"].items()}, "->", dest)


if __name__ == "__main__":
    main()
