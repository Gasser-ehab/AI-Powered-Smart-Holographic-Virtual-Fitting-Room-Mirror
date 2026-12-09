r"""Evaluate every model on the frozen human-written test set (the primary benchmark).

    .venv\Scripts\python experiments\run_human_eval.py configs\experiments\human_eval.yaml

Models and hyper-parameters are exactly those of Stage 4: E1, E2a, E2b retrained on synthetic train (fast,
deterministic), and the E3a DistilBERT seeds with the learning rate chosen in Stage 4 (`tuning.json`).
Nothing is tuned on the human set. A transformer seed is loaded from `artifacts/nlu/<family>_seeds/s<k>` if it
was saved before, otherwise it is trained once (same config and seed) and saved there.

Afterwards:
    .venv\Scripts\python experiments\analyze_run.py results\human\human_test_v1 data\splits\human_test_v1\test.jsonl human_test
(clusters = scenario cards, since utterances written for the same card are correlated).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import yaml

from fashion_nlu.data.io import read_records
from fashion_nlu.evaluation.runner import run_experiment
from fashion_nlu.models.base import NLUModel, Prediction
from fashion_nlu.models.classical import ClassicalNLU, CRFSlotTagger
from fashion_nlu.models.rules import RuleBasedNLU
from fashion_nlu.paths import PROJECT_ROOT
from fashion_nlu.schema.ontology import get_default_ontology


class LoadOrTrain(NLUModel):
    """A transformer seed: load it if saved with the same config, else train it and save it."""

    def __init__(self, name: str, config_kwargs: dict[str, Any], directory: Path) -> None:
        self.name, self.kwargs, self.dir, self.model, self.loaded = name, config_kwargs, directory, None, False

    def fit(self, train, validation):
        from fashion_nlu.models.joint_transformer import JointConfig, JointTransformerNLU

        meta = self.dir / "joint_config.json"
        if meta.exists():
            saved = json.loads(meta.read_text(encoding="utf-8"))["config"]
            mismatch = {k: (saved.get(k), v) for k, v in self.kwargs.items() if saved.get(k) != v}
            if mismatch:
                raise RuntimeError(f"{self.dir} was trained with a different config: {mismatch}")
            self.model, self.loaded = JointTransformerNLU.load(self.dir), True
        else:
            self.model = JointTransformerNLU(self.name, JointConfig(**self.kwargs)).fit(train, validation)
            self.model.save(self.dir)
        return self

    def predict(self, texts: Sequence[str]) -> list[Prediction]:
        return self.model.predict(texts)

    def config(self) -> dict[str, Any]:
        return {**self.model.config(), "loaded_from_disk": self.loaded, "model_dir": str(self.dir)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("config", type=Path)
    cfg = yaml.safe_load(ap.parse_args(argv).config.read_text(encoding="utf-8"))
    p = lambda rel: PROJECT_ROOT / rel  # noqa: E731

    test_path = p(cfg["test_set"]["path"])
    if not (test_path.parent / "FROZEN.json").exists():
        print(f"No frozen human test set at {test_path.parent}. Run scripts/freeze_human_test.py first.")
        return 2
    frozen = json.loads((test_path.parent / "FROZEN.json").read_text(encoding="utf-8"))
    import hashlib
    if hashlib.sha256(test_path.read_bytes()).hexdigest() != frozen["sha256"]:
        print("REFUSED: test.jsonl does not match the hash recorded in FROZEN.json (was it edited?).")
        return 1

    train, val = read_records(p(cfg["data"]["train"])), read_records(p(cfg["data"]["validation"]))
    tests = {cfg["test_set"]["name"]: read_records(test_path)}
    tuning = json.loads(p(cfg["tuning"]).read_text(encoding="utf-8"))
    training = yaml.safe_load(p(cfg["training_config"]).read_text(encoding="utf-8"))["training"]
    seed = cfg["seed"]

    shared_crf = CRFSlotTagger()
    factories: dict[str, Any] = {
        "E1_rules": RuleBasedNLU,
        "E2a_tfidf_lr+crf": lambda: ClassicalNLU("lr", seed=seed, crf=shared_crf),
        "E2b_tfidf_svm+crf": lambda: ClassicalNLU("svm", seed=seed, crf=shared_crf),
    }
    for family, pretrained in cfg["encoders"].items():
        lr = tuning["encoders"][family]["chosen_lr"]
        for s in cfg["seeds"]:
            kwargs = {"pretrained": pretrained, "lr": lr, "seed": s, **training}
            factories[f"{family}_s{s}"] = (lambda n=f"{family}_s{s}", k=kwargs, d=p(cfg["model_store"]) / f"{family}_seeds" / f"s{s}":
                                           LoadOrTrain(n, k, d))

    files = {"train": p(cfg["data"]["train"]), "validation": p(cfg["data"]["validation"]), cfg["test_set"]["name"]: test_path}
    run_experiment(cfg["name"], factories, train, val, tests, get_default_ontology().intent_names, p(cfg["output_dir"]),
                   files, seed, cfg["bootstrap_resamples"], cfg["latency_warmup"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
