r"""Build the interactive presentation (presentation.html, one self-contained page next to the website's index.html).

    .venv\Scripts\python scripts\build_presentation.py --traces   (first time: also records the DistilBERT examples)
    .venv\Scripts\python scripts\build_presentation.py            -> presentation.html

Edit the text in documentation/slides/presentation_src.html. Every result shown is read from results/ here, and the
live demos use the same language engine and garment drawing code as index.html, copied from it at build time.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SLIDES = ROOT / "documentation" / "slides"
TRACES = SLIDES / "distilbert_examples.json"
MODELS = {"E1": "E1_rules", "E2a": "E2a_tfidf_lr+crf", "E2b": "E2b_tfidf_svm+crf", "E3": "E3a_distilbert"}
METRICS = ("intent_accuracy", "intent_macro_f1", "slot_f1", "frame_accuracy")
TRACE_TEXTS = ["show me black shirts under 800 pounds", "try the second one", "do you have it in white?",
               "I want a velvet jumpsuit for a gala", "what goes with these jeans?", "something cheaper",
               "I'll take that green dress but in size M"]
# templates shown on the data slide; their sentences are the corpus's own
TEMPLATES = ["srch-001", "srch-009", "srch-005", "tryo-001", "chng-001", "fltr-001", "cmpr-001", "cmpr-005", "slct-005", "rcmd-001"]


def load(path: str):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def lines(path: str) -> list[dict]:
    return [json.loads(x) for x in (ROOT / path).read_text(encoding="utf-8").splitlines() if x.strip()]


def r4(x):
    return None if x is None else round(x, 4)


def scores(path: str) -> dict:
    fam = load(path)["families"]
    return {k: {m: [r4(fam[v][m]["mean"]), *map(r4, fam[v][m]["ci95_template_cluster"])] for m in METRICS} for k, v in MODELS.items()}


def pairs(path: str) -> dict:
    """Paired differences between models with their 95% intervals, per metric: [a, b, a minus b, low, high]."""
    short = {v: k for k, v in MODELS.items()}
    out = {m: [] for m in METRICS}
    for name, by in load(path)["paired_differences"].items():
        a, b = (short[x] for x in name.split(" - "))
        for m in METRICS:
            out[m].append([a, b, r4(by[m]["point"]), *map(r4, by[m]["ci95"])])
    return out


def challenge() -> list[dict]:
    base = "results/challenge/challenge_v1/predictions/{}__challenge_test.jsonl"
    preds = {k: {r["id"]: r for r in lines(base.format(v + ("_s0" if k == "E3" else "")))} for k, v in MODELS.items()}
    out = []
    for rec in lines("data/splits/challenge_v1/test.jsonl"):
        spans = lambda ss: [[s["start"], s["end"], s["label"]] for s in ss]
        out.append({"t": rec["text"], "i": rec["intent"], "s": spans(rec["spans"]),
                    "p": {k: [p[rec["id"]]["pred_intent"], spans(p[rec["id"]]["pred_spans"])] for k, p in preds.items()}})
    return out


def survival() -> dict:
    """Share of the 300 dialogues with no wrong action up to the end of turn k (all have at least 4 turns), and at the end."""
    out = {}
    for k, v in MODELS.items():
        turns = defaultdict(list)
        name = v + ("_s0" if k == "E3" else "")
        with open(ROOT / f"results/e4/synthetic_v1/turns__{name}__test.csv", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                turns[row["dialogue"]].append(row["chain_ok_prefix"] == "True")
        assert min(map(len, turns.values())) >= 4
        out[k] = [r4(sum(t[i] for t in turns.values()) / len(turns)) for i in (0, 1, 2, 3, -1)]
    return out


def templates() -> list[dict]:
    import yaml

    text = {}
    for f in sorted((ROOT / "data/raw/templates").glob("0*.yaml")):
        raw, n = yaml.safe_load(f.read_text(encoding="utf-8")), 0
        for group in raw["groups"]:
            for t in group["templates"]:
                n += 1
                text[f"{raw['prefix']}-{n:03d}"] = t["t"] if isinstance(t, dict) else t
    split = {}
    for name in ("train", "validation", "test"):
        for rec in lines(f"data/splits/synthetic_v1/{name}.jsonl"):
            split[rec["meta"]["template_id"]] = name
    made = defaultdict(list)
    for rec in lines("data/processed/synthetic_v1.jsonl"):
        made[rec["meta"]["template_id"]].append(
            {"t": rec["text"], "i": rec["intent"], "s": [[s["start"], s["end"], s["label"]] for s in rec["spans"]], "tags": rec["meta"]["variation_tags"]})
    return [{"id": i, "m": text[i], "split": split.get(i), "u": made[i]} for i in TEMPLATES]


def data() -> dict:
    e4 = load("results/e4/synthetic_v1/results.json")["models"]
    brk = load("results/challenge/challenge_v1/breakdown__challenge_test.json")
    ctx = {}
    for k, v in MODELS.items():
        t = e4[v + ("_s0" if k == "E3" else "")]["test"]
        ctx[k] = {"off": r4(t["turn_success_stateless"]), "on": r4(t["turn_success_stateful"]), "chain": r4(t["turn_success_chain"]),
                  "ctx": r4(t["turn_success_stateful_context_turns"]), "ref": r4(t["reference_resolution_accuracy"]), "dlg": r4(t["dialogue_success_chain"])}
    e3 = e4["E3a_distilbert_s0"]
    return {
        "home": scores("results/stage4/synthetic_v1/family_stats__synthetic_test.json"),
        "away": scores("results/challenge/challenge_v1/family_stats__challenge_test.json"),
        "homePairs": pairs("results/stage4/synthetic_v1/family_stats__synthetic_test.json"),
        "awayPairs": pairs("results/challenge/challenge_v1/family_stats__challenge_test.json"),
        "breakdown": {k: {a: r4(b) for a, b in brk["families"][v].items() if a.startswith(("recall", "intent_accuracy"))} for k, v in MODELS.items()},
        "unknown": brk["n_unknown_spans"], "context": ctx, "survival": survival(),
        "tau": [[r4(p["tau"]), r4(p["success"]), r4(p["wrong_action"]), r4(p["clarification"]), r4(p["utility"])] for p in e3["validation_tau_curve"]],
        "tauTest": {k: r4(v) for k, v in e3["test"]["clarify_policy"].items()},
        "challenge": challenge(), "templates": templates(), "traces": json.loads(TRACES.read_text(encoding="utf-8")),
    }


def record_traces() -> None:
    """Run the saved DistilBERT (seed 0) once on a few sentences and keep its word pieces, tags and intent probabilities."""
    import torch

    from fashion_nlu.models.joint_transformer import JointTransformerNLU
    from fashion_nlu.preprocessing.tokenize import tokenize

    nlu = JointTransformerNLU.load(ROOT / "artifacts/nlu/E3a_distilbert_seeds/s0", device="cpu")
    nlu.model.eval()
    out = []
    for text in TRACE_TEXTS:
        enc, _, first = nlu._encode([text])
        with torch.no_grad():
            li, ls = nlu.model(enc["input_ids"], enc["attention_mask"])
        probs = torch.softmax(li.float(), -1)[0].tolist()
        tags = [nlu.tags[i] for i in ls.argmax(-1)[0].tolist()]
        pieces = nlu.tokenizer.convert_ids_to_tokens(enc["input_ids"][0].tolist())
        out.append({"t": text, "words": [t.text for t in tokenize(text)], "pieces": pieces, "word_ids": enc.word_ids(0),
                    "tags": [tags[p] for p in first[0]], "probs": {k: round(v, 4) for k, v in zip(nlu.intents, probs)}})
    TRACES.write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    print("->", TRACES)


def between(text: str, start: str, end: str) -> str:
    a = text.index(start)
    return text[a:text.index(end, a)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--traces", action="store_true", help="re-record the DistilBERT examples (needs torch and the saved model)")
    if ap.parse_args().traces or not TRACES.exists():
        record_traces()
    site = (ROOT / "index.html").read_text(encoding="utf-8")
    engine = between(site, '<script id="engine">', "</script>").split(">", 1)[1]
    garments = between(site, "(function () {\nconst W = 768", "\n</script>")
    dress = between(site, "const GROUPS = {", "function createAvatar(") + between(site, "const vec = {", "const dressing = (")
    page = (SLIDES / "presentation_src.html").read_text(encoding="utf-8")
    payload = json.dumps(data(), ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    for mark, code in (("/*ENGINE*/", engine), ("/*GARMENTS*/", garments), ("/*DRESS*/", dress), ("/*DATA*/null", payload)):
        assert page.count(mark) == 1, mark
        page = page.replace(mark, code)
    out = ROOT / "presentation.html"
    out.write_text(page, encoding="utf-8", newline="\n")
    print(f"-> {out} ({out.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
