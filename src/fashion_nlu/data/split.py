"""Group-aware, intent-stratified train/validation/test split with a near-duplicate leakage audit.

1. Group: records sharing `meta.paraphrase_group` (template id, or a human paraphrase set) are
   assigned to one split together. Records without a group form singleton groups.
2. Stratify: within each intent, groups are shuffled (seeded) and assigned greedily to the split
   furthest below its target share, so every intent appears in every split when it has >= 3 groups.
3. Audit: char 3-5-gram TF-IDF cosine between every validation/test record and all training records.
   Evaluation records whose maximum similarity is >= threshold are removed from evaluation and listed
   in the manifest (policy: never move them into training, to keep group integrity).
4. Manifest: seed, ratios, counts, group ids per split, similarity statistics, dropped ids, and the
   SHA-256 of every output file, so a reported result can be tied to exact data.

Run:  python -m fashion_nlu.data.split --config configs/corpus.yaml
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer

from fashion_nlu.data.io import read_records, write_records
from fashion_nlu.paths import PROJECT_ROOT
from fashion_nlu.preprocessing.normalize import normalize_text
from fashion_nlu.schema.records import UtteranceRecord

SPLITS = ("train", "validation", "test")


def group_key(record: UtteranceRecord) -> str:
    return record.meta.paraphrase_group or f"__single__{record.id}"


def assign_groups(records: Sequence[UtteranceRecord], ratios: dict[str, float], seed: int) -> dict[str, str]:
    """Return {group_id: split}."""
    groups: dict[str, list[UtteranceRecord]] = defaultdict(list)
    for r in records:
        groups[group_key(r)].append(r)
    intents_of = {g: {r.intent for r in rs} for g, rs in groups.items()}
    mixed = [g for g, ints in intents_of.items() if len(ints) > 1]
    if mixed:
        raise ValueError(f"paraphrase groups with more than one intent: {mixed[:5]}")

    by_intent: dict[str, list[str]] = defaultdict(list)
    for g, ints in intents_of.items():
        by_intent[next(iter(ints))].append(g)

    assignment: dict[str, str] = {}
    for intent in sorted(by_intent):
        group_ids = sorted(by_intent[intent])
        random.Random(f"{seed}:{intent}").shuffle(group_ids)
        total = sum(len(groups[g]) for g in group_ids)
        filled = {s: 0 for s in SPLITS}
        # Guarantee one group in each evaluation split first (when possible), then fill by deficit.
        order = list(group_ids)
        if len(order) >= 3:
            for s in ("test", "validation"):
                g = order.pop()
                assignment[g] = s
                filled[s] += len(groups[g])
        for g in order:
            deficit = {s: ratios[s] * total - filled[s] for s in SPLITS}
            s = max(SPLITS, key=lambda k: (deficit[k] / max(ratios[k], 1e-9), k == "train"))
            assignment[g] = s
            filled[s] += len(groups[g])
    return assignment


def coverage_score(records: Sequence[UtteranceRecord], assignment: dict[str, str],
                   ratios: dict[str, float], min_count: int = 5) -> tuple[int, int, int, int, float]:
    """Lower is better, compared lexicographically, test first (the test split is what gets reported):
    (#labels missing from test, #labels missing from validation, #labels below min_count in test,
     #labels below min_count in validation, total deviation of split sizes from the target ratios).
    Labels = slot labels + context phenomena, so slot F1 and the context analysis (RQ3) are measurable."""
    def labels_of(r: UtteranceRecord) -> list[str]:
        return [sp.label for sp in r.spans] + [f"ctx:{p}" for p in r.context.phenomena]

    counts = {s: Counter() for s in SPLITS}
    sizes = Counter()
    for r in records:
        s = assignment[group_key(r)]
        sizes[s] += 1
        counts[s].update(labels_of(r))
    labels = {lab for r in records for lab in labels_of(r)}
    missing = lambda s: sum(1 for lab in labels if counts[s][lab] == 0)  # noqa: E731
    low = lambda s: sum(1 for lab in labels if counts[s][lab] < min_count)  # noqa: E731
    n = len(records)
    deviation = sum(abs(sizes[s] / n - ratios[s]) for s in SPLITS)
    return missing("test"), missing("validation"), low("test"), low("validation"), round(deviation, 4)


def choose_assignment(records: Sequence[UtteranceRecord], ratios: dict[str, float], seed: int,
                      n_trials: int = 300) -> tuple[dict[str, str], int, tuple[int, int, int, int, float]]:
    """Try `n_trials` seeded group assignments and keep the one with the best slot coverage.
    Deterministic for a given seed; the chosen trial index is recorded in the manifest."""
    best: tuple[dict[str, str], int, tuple[int, int, int, int, float]] | None = None
    for trial in range(n_trials):
        assignment = assign_groups(records, ratios, int(f"{seed}{trial:03d}"))
        score = coverage_score(records, assignment, ratios)
        if best is None or score < best[2]:
            best = (assignment, trial, score)
    assert best is not None
    return best


def leakage_audit(train: Sequence[UtteranceRecord], evaluation: Sequence[UtteranceRecord]) -> np.ndarray:
    """Max char-n-gram cosine similarity of each evaluation record to any training record."""
    if not train or not evaluation:
        return np.zeros(len(evaluation))
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=False)
    norm = lambda rs: [normalize_text(r.text).text for r in rs]  # noqa: E731
    x_train = vec.fit_transform(norm(train))
    x_eval = vec.transform(norm(evaluation))
    sims = (x_eval @ x_train.T).max(axis=1)
    return np.asarray(sims.todense()).ravel()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def split_corpus(records: Sequence[UtteranceRecord], ratios: dict[str, float], seed: int,
                 threshold: float, out_dir: Path) -> dict[str, Any]:
    assignment, trial, score = choose_assignment(records, ratios, seed)
    parts: dict[str, list[UtteranceRecord]] = {s: [] for s in SPLITS}
    for r in records:
        parts[assignment[group_key(r)]].append(r)

    audit: dict[str, Any] = {}
    dropped: dict[str, list[str]] = {}
    for s in ("validation", "test"):
        sims = leakage_audit(parts["train"], parts[s])
        keep = sims < threshold
        dropped[s] = [r.id for r, k in zip(parts[s], keep) if not k]
        audit[s] = {
            "max_similarity_mean": float(sims.mean()) if len(sims) else None,
            "max_similarity_p95": float(np.percentile(sims, 95)) if len(sims) else None,
            "n_at_or_above_threshold": int((~keep).sum()),
        }
        parts[s] = [r for r, k in zip(parts[s], keep) if k]

    out_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    for s in SPLITS:
        path = out_dir / f"{s}.jsonl"
        write_records(parts[s], path)
        try:
            shown = path.resolve().relative_to(PROJECT_ROOT).as_posix()
        except ValueError:  # output outside the project (e.g. a temporary directory)
            shown = path.resolve().as_posix()
        files[s] = {"path": shown, "sha256": _sha256(path), "n": len(parts[s])}

    manifest = {
        "seed": seed,
        "chosen_trial": trial,
        "coverage_score_before_dedup": dict(zip(
            ["test_labels_missing", "validation_labels_missing", "test_labels_below_5", "validation_labels_below_5",
             "size_ratio_deviation"], score)),
        "ratios": ratios,
        "near_duplicate_threshold": threshold,
        "similarity": "max cosine, char_wb 3-5-gram TF-IDF fitted on train, normalised text",
        "files": files,
        "intent_counts": {s: dict(sorted(Counter(r.intent for r in parts[s]).items())) for s in SPLITS},
        "groups": {s: sorted({group_key(r) for r in parts[s]}) for s in SPLITS},
        "leakage_audit": audit,
        "dropped_from_evaluation": dropped,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Group-aware split + leakage audit")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "corpus.yaml"))
    args = parser.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    records = read_records(PROJECT_ROOT / cfg["output"]["corpus"])
    m = split_corpus(records, cfg["split"]["ratios"], cfg["split"]["seed"], cfg["split"]["near_duplicate_threshold"],
                     PROJECT_ROOT / cfg["output"]["splits_dir"])
    print(json.dumps({s: m["files"][s]["n"] for s in SPLITS}), json.dumps(m["leakage_audit"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
