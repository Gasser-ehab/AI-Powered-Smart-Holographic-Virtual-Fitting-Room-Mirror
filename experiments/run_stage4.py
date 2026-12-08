r"""Stage 4 step 2: train/evaluate E1, E2a, E2b and E3 (5 seeds per encoder) once on the test set(s).

Requires tuning.json from tune_transformers.py.

    .venv\Scripts\python experiments\run_stage4.py configs\experiments\transformers.yaml
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import yaml

from fashion_nlu.data.io import read_records
from fashion_nlu.evaluation.runner import run_experiment
from fashion_nlu.models.classical import ClassicalNLU, CRFSlotTagger
from fashion_nlu.models.joint_transformer import JointConfig, JointTransformerNLU
from fashion_nlu.models.rules import RuleBasedNLU
from fashion_nlu.paths import PROJECT_ROOT
from fashion_nlu.schema.ontology import get_default_ontology


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config", type=Path)
    cfg = yaml.safe_load(ap.parse_args().config.read_text(encoding="utf-8"))
    p = lambda rel: PROJECT_ROOT / rel  # noqa: E731
    out_dir = p(cfg["output_dir"])
    tuning = json.loads((out_dir / "tuning.json").read_text(encoding="utf-8"))
    train, val = read_records(p(cfg["data"]["train"])), read_records(p(cfg["data"]["validation"]))
    tests = {k: read_records(p(v)) for k, v in cfg["test_sets"].items()}
    seed = cfg["seed"]

    shared_crf = CRFSlotTagger()
    baselines = {
        "E1_rules": RuleBasedNLU,
        "E2a_tfidf_lr+crf": lambda: ClassicalNLU("lr", seed=seed, crf=shared_crf),
        "E2b_tfidf_svm+crf": lambda: ClassicalNLU("svm", seed=seed, crf=shared_crf),
    }
    factories = {m: baselines[m] for m in cfg["baselines"]}
    for name, pretrained in cfg["encoders"].items():
        lr = tuning["encoders"][name]["chosen_lr"]
        for s in cfg["seeds"]:
            factories[f"{name}_s{s}"] = (lambda n=name, pt=pretrained, lr=lr, s=s: JointTransformerNLU(
                f"{n}_s{s}", JointConfig(pretrained=pt, lr=lr, seed=s, **cfg["training"])))

    keep = cfg.get("keep_model")
    best = {"score": -1.0}

    def after_fit(model_name, model, val_metrics):
        if not keep or not model_name.startswith(keep["family"] + "_s"):
            return
        score = (val_metrics["intent"]["macro_f1"] + val_metrics["slots"]["micro"]["f1"]) / 2
        if score > best["score"]:
            best.update(score=score, model=model_name)
            target = p(keep["dir"])
            if target.exists():
                shutil.rmtree(target)
            model.save(target)
            (target / "selection.json").write_text(json.dumps(
                {"model": model_name, "validation_selection_score": score}, indent=2), encoding="utf-8")

    files = {"train": p(cfg["data"]["train"]), "validation": p(cfg["data"]["validation"]),
             **{k: p(v) for k, v in cfg["test_sets"].items()}}
    run_experiment(cfg["name"], factories, train, val, tests, get_default_ontology().intent_names, out_dir,
                   files, seed, cfg["bootstrap_resamples"], cfg["latency_warmup"], after_fit=after_fit)
    print("kept for the API:", best.get("model"))


if __name__ == "__main__":
    main()
