r"""Run Stage 3 baselines (E1, E2a, E2b) from a YAML config.

    .venv\Scripts\python experiments\run_baselines.py configs\experiments\baselines.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from fashion_nlu.data.io import read_records
from fashion_nlu.evaluation.runner import run_experiment
from fashion_nlu.models.classical import ClassicalNLU, CRFSlotTagger
from fashion_nlu.models.rules import RuleBasedNLU
from fashion_nlu.paths import PROJECT_ROOT
from fashion_nlu.schema.ontology import get_default_ontology


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config", type=Path)
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    p = lambda rel: PROJECT_ROOT / rel  # noqa: E731
    train, val = read_records(p(cfg["data"]["train"])), read_records(p(cfg["data"]["validation"]))
    tests = {k: read_records(p(v)) for k, v in cfg["test_sets"].items()}
    seed = cfg["seed"]
    shared_crf = CRFSlotTagger()  # trained once, shared by E2a and E2b
    available = {
        "E1_rules": RuleBasedNLU,
        "E2a_tfidf_lr+crf": lambda: ClassicalNLU("lr", seed=seed, crf=shared_crf),
        "E2b_tfidf_svm+crf": lambda: ClassicalNLU("svm", seed=seed, crf=shared_crf),
    }
    factories = {m: available[m] for m in cfg["models"]}
    files = {"train": p(cfg["data"]["train"]), "validation": p(cfg["data"]["validation"]),
             **{k: p(v) for k, v in cfg["test_sets"].items()}}
    run_experiment(cfg["name"], factories, train, val, tests, get_default_ontology().intent_names,
                   p(cfg["output_dir"]), files, seed, cfg["bootstrap_resamples"], cfg["latency_warmup"])


if __name__ == "__main__":
    main()
