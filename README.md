# AI-Powered Smart Holographic Virtual Fitting Room Mirror

*A Context-Aware Conversational Fashion Assistant with Voice-Controlled Virtual Try-On*
ICE 354 – Natural Language Processing, Faculty of Engineering, Suez Canal University.

The research contribution is the **context-aware NLU engine** (`src/fashion_nlu`): intent classification,
slot filling, dialogue state tracking and reference resolution for fashion-shopping requests. Speech, the
3D avatar and virtual try-on are integration layers around it.

**Current status: Stage 3 (baselines) done on synthetic data.** Rule-based (E1) and TF-IDF + LR/SVM with a
CRF slot tagger (E2) were evaluated once on the synthetic test set; see
`documentation/stage3_baselines_report.md`. The human-written test set (the primary benchmark) is still being
collected by the team, so no claim about real-user performance can be made yet.
See `documentation/00_audit_and_research_plan.md` for the audit, design and roadmap.

## Layout
```
configs/ontology.yaml          intents, slots, canonical values (single source of truth)
src/fashion_nlu/
  schema/                      ontology loader; Pydantic records (annotation + API output)
  preprocessing/               offset-preserving normalisation, tokeniser, value normaliser
  data/                        JSONL I/O, span<->BIO, markup, generator, split, stats, validator,
                               human-sheet importer, inter-annotator agreement
  models/                      base interface, lexicon matcher, E1 rules, E2 classical (TF-IDF LR/SVM, CRF)
  evaluation/                  metrics (intent, span F1, frame acc., ECE, bootstrap, McNemar), runner
configs/experiments/           experiment configs (baselines.yaml)
experiments/                   run_baselines.py, analyze_baselines.py, plot_baselines.py
results/baselines/             predictions, error CSVs, metrics, figures, RUN_LOG.md
configs/corpus.yaml            corpus generation + split configuration (seeds)
scripts/                       build_corpus.py, build_schema_examples.py, export_json_schema.py,
                               sample_iaa_subset.py
data/raw/templates/            generator templates + fillers (AI-drafted, team-reviewed)
data/raw/human/                scenario cards and sheets for the human test set
data/                          schema/, examples/, processed/, splits/
results/dataset_stats/         generated dataset statistics
documentation/                 audit & plan, annotation guidelines, data collection protocol, dataset card
tests/                         pytest suite
```

## Setup (Windows, Python 3.11)
```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip install -r requirements-ml.txt
.venv\Scripts\python -m pip install -e .
```

## Commands
```powershell
.venv\Scripts\python -m pytest                                              # unit tests
.venv\Scripts\python scripts\build_corpus.py                                 # generate -> validate -> split -> stats
.venv\Scripts\python scripts\build_schema_examples.py                       # regenerate examples
.venv\Scripts\python scripts\export_json_schema.py                          # regenerate JSON Schemas
.venv\Scripts\python -m fashion_nlu.data.validate data\examples\schema_examples.jsonl
.venv\Scripts\python experiments\run_baselines.py configs\experiments\baselines.yaml   # evaluates the TEST set: run once
.venv\Scripts\python experiments\analyze_baselines.py results\baselines\synthetic_v1 data\splits\synthetic_v1\test.jsonl synthetic_test
.venv\Scripts\python experiments\plot_baselines.py results\baselines\synthetic_v1 synthetic_test
```

## Privacy
No camera or microphone input is processed by this code. No personal images, audio or names are stored in
`data/`. See §14 of the plan for the commitments that apply to later stages.
