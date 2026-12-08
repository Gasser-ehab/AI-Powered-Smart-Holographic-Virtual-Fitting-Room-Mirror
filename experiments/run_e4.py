r"""Stage 5 / E4: context experiment. Fits NLU models on train, simulates validation/test dialogues,
tunes the clarification threshold on validation dialogues, evaluates once on test dialogues.

    .venv\Scripts\python experiments\run_e4.py configs\experiments\e4_context.yaml
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path

import yaml

from fashion_nlu.data.io import read_records
from fashion_nlu.dialogue.catalog import generate_catalog, load_catalog, save_catalog
from fashion_nlu.dialogue.manager import DialogueManager
from fashion_nlu.dialogue.simulator import simulate
from fashion_nlu.evaluation.dialogue_eval import (
    dialogue_bootstrap, paired_dialogue_bootstrap, summarize, tune_tau, turn_rows,
)
from fashion_nlu.evaluation.runner import environment, sha256
from fashion_nlu.models.base import PredSpan, Prediction
from fashion_nlu.models.classical import ClassicalNLU, CRFSlotTagger
from fashion_nlu.models.rules import RuleBasedNLU
from fashion_nlu.paths import PROJECT_ROOT


def gold_predictions(records):
    return {r.id: Prediction(r.intent, [PredSpan(s.start, s.end, s.label, s.value, s.role) for s in r.spans], None) for r in records}


def dump_dialogues(dialogues, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for d in dialogues:
            f.write(json.dumps({"id": d.id, "turns": [{"utterance_id": t.record.id, "text": t.record.text,
                                "gold_intent": t.record.intent, "needs_context": t.needs_context,
                                "gold_outcome": asdict(t.gold_outcome)} for t in d.turns]}, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config", type=Path)
    cfg = yaml.safe_load(ap.parse_args().config.read_text(encoding="utf-8"))
    p = lambda rel: PROJECT_ROOT / rel  # noqa: E731
    out = p(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    train, val, test = (read_records(p(cfg["data"][k])) for k in ("train", "validation", "test"))

    cc = cfg["catalog"]
    cat_path = p(cc["path"])
    if not cat_path.exists():
        save_catalog(generate_catalog(cc["seed"], cc["models_per_category"], cc["colors_per_model"]), cat_path)
    dm = DialogueManager(load_catalog(cat_path))
    dc = cfg["dialogues"]
    dlg = {
        "validation": simulate(val, dm, dc["validation"]["n"], dc["validation"]["seed"], dc["min_turns"], dc["max_turns"], "val"),
        "test": simulate(test, dm, dc["test"]["n"], dc["test"]["seed"], dc["min_turns"], dc["max_turns"], "test"),
    }
    for split, ds in dlg.items():
        dump_dialogues(ds, out / f"dialogues_{split}.jsonl")

    seed = cfg["seed"]
    shared_crf = CRFSlotTagger()
    factories = {
        "E1_rules": RuleBasedNLU,
        "E2a_tfidf_lr+crf": lambda: ClassicalNLU("lr", seed=seed, crf=shared_crf),
        "E2b_tfidf_svm+crf": lambda: ClassicalNLU("svm", seed=seed, crf=shared_crf),
    }
    models = list(cfg["models"])
    tdir = p(cfg["transformer_dir"]) if cfg.get("transformer_dir") else None
    if tdir and (tdir / "joint_model.pt").exists():
        from fashion_nlu.models.joint_transformer import JointTransformerNLU
        sel = json.loads((tdir / "selection.json").read_text(encoding="utf-8"))
        name = "E3a_" + sel["model"].split("_", 1)[1]
        factories[name] = lambda: JointTransformerNLU.load(tdir)
        models.append(name)

    results = {"experiment": cfg["name"], "environment": environment(),
               "data": {k: {"path": cfg["data"][k], "sha256": sha256(p(cfg["data"][k]))} for k in cfg["data"]},
               "catalog": {"path": cc["path"], "sha256": sha256(cat_path), "n_items": len(dm.items)},
               "dialogues": {s: {"n": len(ds), "turns": sum(len(d.turns) for d in ds)} for s, ds in dlg.items()},
               "models": {}}
    summary_rows = []
    for m in models:
        print(f"[{m}]", flush=True)
        if m == "GOLD_NLU":
            preds = {s: gold_predictions(recs) for s, recs in (("validation", val), ("test", test))}
            fitted_cfg = {"note": "gold intent and spans (upper bound / sanity check)"}
        else:
            model = factories[m]()
            if m.startswith(("E1", "E2")):
                model.fit(train, val)
            preds = {}
            for s, recs in (("validation", val), ("test", test)):
                ids = sorted({t.record.id for d in dlg[s] for t in d.turns})
                texts = {r.id: r.text for r in recs}
                preds[s] = dict(zip(ids, model.predict([texts[i] for i in ids])))
            fitted_cfg = model.config()
        val_rows = turn_rows(dm, dlg["validation"], preds["validation"])
        tau, curve = tune_tau(val_rows)
        test_rows = turn_rows(dm, dlg["test"], preds["test"])
        s = summarize(test_rows, dlg["test"], tau)
        n = cfg["bootstrap_resamples"]
        s["ci95_dialogue"] = {k: dialogue_bootstrap(test_rows, k, n, seed) for k in
                              ("stateless_ok", "stateful_ok", "chain_ok_turn")}
        s["ci95_dialogue"]["stateful_ok_context_turns"] = dialogue_bootstrap(test_rows, "stateful_ok", n, seed, "needs_context")
        s["stateful_minus_stateless_ci95"] = paired_dialogue_bootstrap(test_rows, "stateful_ok", "stateless_ok", n, seed)
        results["models"][m] = {"config": fitted_cfg, "validation_tau_curve": curve, "test": s,
                                "validation": summarize(val_rows, dlg["validation"], tau)}
        with open(out / f"turns__{m}__test.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(test_rows[0]) + ["manual_category"])
            w.writeheader()
            w.writerows([{**x, "manual_category": ""} for x in test_rows])
        cp = s["clarify_policy"]
        summary_rows.append({"model": m, "intent_acc": s["intent_accuracy"], "turn_stateless": s["turn_success_stateless"],
                             "turn_stateful": s["turn_success_stateful"], "ctx_turns_stateless": s["turn_success_stateless_context_turns"],
                             "ctx_turns_stateful": s["turn_success_stateful_context_turns"],
                             "ref_resolution": s["reference_resolution_accuracy"], "dialogue_success": s["dialogue_success_chain"],
                             "tau": cp["tau"], "clarify_success": cp["success"], "clarify_wrong": cp["wrong_action"],
                             "clarify_rate": cp["clarification"]})
        print("  " + ", ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in summary_rows[-1].items()), flush=True)

    (out / "results.json").write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    with open(out / "summary.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0]))
        w.writeheader()
        w.writerows([{k: f"{v:.4f}" if isinstance(v, float) else v for k, v in r.items()} for r in summary_rows])
    with open(out / "RUN_LOG.md", "a", encoding="utf-8") as f:
        f.write(f"- {results['environment']['timestamp']}: `{cfg['name']}` models {models}; tau tuned on validation dialogues; "
                f"test dialogues evaluated once\n")


if __name__ == "__main__":
    main()
