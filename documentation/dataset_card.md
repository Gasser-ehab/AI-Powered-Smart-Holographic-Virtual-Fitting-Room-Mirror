# Dataset Card — FashionNLU

Status on 2026-12-16: **`synthetic_v1` built; `challenge_v1` labelled and frozen; human test set not yet collected.**
All `synthetic_v1` numbers below were produced by `scripts/build_corpus.py` (full tables: `results/dataset_stats/synthetic_v1/stats.md`,
split manifest: `data/splits/synthetic_v1/manifest.json`). They describe data that exists, not targets.
Rebuilding with the same config reproduces identical files (verified: identical SHA-256 across two clean builds).

## 1. Components
| Component | Origin | Role in experiments | Status |
|---|---|---|---|
| `synthetic_v1` | Template-generated. Templates and fillers drafted by an AI assistant (Claude), to be reviewed by the team | Training, validation, and an **in-distribution** test set (held-out templates) | Built |
| `human_test_v1` | Written by team members (and consenting volunteers) from situation cards; annotated by the team | **Primary test set** (out-of-template generalisation) | To be collected (`documentation/data_collection_protocol.md`) |
| `challenge_v1` | 162 supplied requests outside our templates: 150 from a typed list, 12 found only on supplied handwritten pages. The list says it mimics real input; author unconfirmed | Second test set (other wording, **synthetic**) | Frozen and evaluated once on 2026-12-16; slot labels not human-reviewed |
| `schema_examples` | Examples from the course brief and proposal | Documentation and unit tests only | Built; never used in any split or statistic |
| SIMMC 2.0 re-annotated subset | Kottur et al., EMNLP 2021 | Optional OOD test | Not started; licence (reported CC-BY-NC-SA-4.0) to be confirmed first |

**None of the synthetic data is real user data**, and it must never be described as such. Every record carries
`meta.source` (`template_generated` or `external_synthetic`) and `meta.author` (`LLM-draft` until a team member reviews the template file).

## 2. synthetic_v1 — how it was built
- **Templates**: 273 markup templates over 8 intents (SEARCH 48, SMALL_TALK_HELP 45, TRY_ON 37, CHANGE_ATTRIBUTE 33,
  FILTER_PRICE 32, RECOMMEND 30, SELECT 26, COMPARE 22) in `data/raw/templates/*.yaml`. Placeholders are filled from
  `fillers.yaml` / the ontology lexicon. Prices are sampled from EGP (85%) and USD (15%) amounts in several surface
  forms (digits, thousands separators, `1.5k`, number words).
- **Plausibility filter**: attribute–category pairs listed as implausible are rejected (e.g. sleeve styles on bags).
- **Price consistency**: utterances with both bounds require min < max in one currency.
- **Augmentation** (configured probabilities): polite prefix/suffix 0.25 (not for statements or small talk), one
  keyboard-style typo 0.08, ASR style (lower-case, no punctuation) 0.15, casing variation otherwise.
  Deduplication is applied to the *clean* realization so augmentation cannot inflate a template's share.
- **Gold labels are known by construction**: spans, canonical values (checked against the lexicon by the validator),
  context phenomena (per template group), and expected action frames (`fashion_nlu.schema.actions`).
- **Validation**: 0 errors, 0 warnings; 78 INFO items, i.e. spans whose value the lexicon cannot re-derive, almost all
  produced by injected typos (expected: the gold value is kept).

## 3. Splits (seed 20261208)
Group-aware: all utterances from one template stay in one split, so every evaluation utterance comes from a template
never seen in training. Assignment is stratified by intent, then chosen among 300 seeded candidates to maximise label
coverage of the **test** split first (chosen trial 216: every slot label and context phenomenon occurs in test).

| split | records | templates | with slots | needs context | mean tokens | SHA-256 (first 12) |
|---|---|---|---|---|---|---|
| train | 1116 | 185 | 1056 | 784 | 5.97 | 612193b9fdf4 |
| validation | 250 | 45 | 235 | 184 | 6.10 | 326ac31ce9b1 |
| test | 254 | 42 | 240 | 186 | 6.47 | eae0b40da34a |

Intent distribution:

| intent | train | validation | test |
|---|---|---|---|
| CHANGE_ATTRIBUTE | 173 | 38 | 37 |
| COMPARE_ITEMS | 124 | 26 | 34 |
| FILTER_PRICE | 134 | 28 | 30 |
| RECOMMEND_OUTFIT | 147 | 38 | 37 |
| SEARCH_CLOTHING | 198 | 48 | 42 |
| SELECT_ITEM | 146 | 30 | 30 |
| SMALL_TALK_HELP | 58 | 14 | 14 |
| TRY_ON_ITEM | 136 | 28 | 30 |

**Leakage audit** (max char 3–5-gram TF-IDF cosine of each evaluation utterance to any training utterance):
validation mean 0.58 / p95 0.83; test mean 0.57 / p95 0.79. Utterances at or above the 0.90 threshold were removed
from evaluation: 8 from validation (templates `chng-018`, `fltr-012`), 1 from test (`tryo-002-04`).

## 4. Known limitations (to be reported in the paper)
1. **Synthetic style**: train and the synthetic test share one author's (an LLM's) phrasing habits, even across held-out
   templates. Synthetic-test scores are expected to be optimistic; the human test set is the primary benchmark.
2. **Lexicon overlap favours rule-based methods**: fillers come from the same lexicon the rule baseline will use, so the
   rule baseline's slot recall on synthetic data is inflated by construction. It must be compared on human data.
3. **Rare labels are thin**: in test, PRICE_RELATIVE (3 spans), `relative_price` (3) and `anaphoric_other` (1) have
   fewer than 5 examples, and OCCASION has none in validation. Per-label metrics for these are not reliable. More
   templates for these phenomena are the fix (planned for v2, after the team's review).
4. **Class imbalance**: SMALL_TALK_HELP has fewer examples (literal templates only); macro-F1 is reported for this reason.
5. **English only**; no Arabic or code-switching, although the deployment context is Egypt (EGP prices are the default).
6. **Single-turn**: `synthetic_v1` marks context dependence per utterance but carries no dialogue history.
   *Partly addressed in Stage 5:* `fashion_nlu.dialogue.simulator` builds seeded multi-turn dialogues from the
   annotated utterances of each split, with gold item IDs on a synthetic catalogue
   (`results/e4/synthetic_v1/dialogues_*.jsonl`). These are simulated, not collected; real follow-ups
   (ellipsis, corrections) are under-represented. Human dialogues are still to be collected by the team.
7. **Templates not yet human-reviewed** at the time of this build (author field `LLM-draft`).

## 5. challenge_v1
- **Source and labels**: `data/raw/challenge/README.md`. The intents came with the requests; an AI assistant mapped the
  slots to our guidelines before any model was run. No person has reviewed the labels. 18 of the 30 handwritten
  sentences repeat the typed list, so they were counted once.
- **Content**: SEARCH 60, CHANGE_ATTRIBUTE 21, RECOMMEND 20, FILTER_PRICE 15, TRY_ON 15, SELECT 12, COMPARE 11,
  SMALL_TALK_HELP 8. 664 gold spans, 124 of them words with no value in the ontology. 8 requests are flagged as
  fitting more than one intent.
- **Overlap with training**: highest character n-gram cosine 0.868; none reaches the 0.90 leakage threshold.
- **Licence**: none was stated with the list. Confirm its author and permission before sharing the set outside the team.
- **Use**: frozen (`data/splits/challenge_v1/FROZEN.json`), test only, never for tuning or training. It does not
  replace the human test set and says nothing about real shoppers.

## 6. Licence and ethics
Synthetic data and templates: created for this project. No personal data, images or audio. The human test set
collects text only, with writer codes instead of names; volunteer consent is recorded outside the repository.
