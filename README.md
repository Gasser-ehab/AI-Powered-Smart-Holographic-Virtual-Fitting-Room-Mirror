# AI-Powered Smart Holographic Virtual Fitting Room Mirror

*A Context-Aware Conversational Fashion Assistant with Voice-Controlled Virtual Try-On*
ICE 354 – Natural Language Processing, Faculty of Engineering, Suez Canal University.

**Demonstration website:** https://gasser-ehab.github.io/AI-Powered-Smart-Holographic-Virtual-Fitting-Room-Mirror/
(`index.html`; a browser version of the rules and dialogue manager, without DistilBERT or photo try-on).

**Interactive presentation:** https://gasser-ehab.github.io/AI-Powered-Smart-Holographic-Virtual-Fitting-Room-Mirror/presentation.html
(23 slides with live demonstrations; arrow keys move, N shows the speaker notes, F is full screen). It is built from
`documentation/slides/presentation_src.html` and the files in `results/` by `python scripts/build_presentation.py`.

The research contribution is the **context-aware NLU engine** (`src/fashion_nlu`): intent classification,
slot filling, dialogue state tracking and reference resolution for fashion-shopping requests. Speech, the
3D avatar and virtual try-on are integration layers around it.

**Current status (2026-12-16), all on synthetic data:**
- Stage 3 (baselines) done: rule-based (E1) and TF-IDF + LR/SVM with a CRF slot tagger (E2), evaluated once on
  the synthetic test set. See `documentation/stage3_baselines_report.md`.
- Stage 4 (joint transformer) done for DistilBERT (5 seeds, CPU). BERT-base was not run (no GPU in time).
  See `documentation/stage4_transformers_report.md`.
- Stage 5 (dialogue state tracking, reference resolution, E4 "does context help?") done for E1, E2 and
  DistilBERT on simulated dialogues. See `documentation/stage5_context_report.md`.
- Stage 7 (HTTP API + text chat demo) works and is tested; it uses the saved DistilBERT model if present
  (`artifacts/`, not committed; recreate with `run_stage4.py`), otherwise the rule model.
- Demo integration layers (2026-12-09) are built and tested for function, **not evaluated**: the smart-mirror
  page with hands-free voice input (faster-whisper, local CPU), a phone mounted in the mirror as its live camera,
  a 3D hologram avatar (Three.js) and photo virtual try-on (CatVTON on the GPU, separate service). See `documentation/demo_integration.md`.
- Challenge set (2026-12-16): 162 supplied requests that do not come from our templates, frozen and evaluated once
  (`results/challenge/challenge_v1`, provenance in `data/raw/challenge/README.md`). On it the rules drop from 0.949 to
  0.691 intent accuracy and DistilBERT from 0.872 to 0.767. The set is synthetic by its own description, its author is
  unconfirmed and its slot labels have not been reviewed by a person, so it is **not** the human test set.
- Paper: `documentation/paper/ICE354_paper.pdf` and `.docx`, built by `scripts/build_paper.py` from
  `documentation/paper_draft.md` (edit the text there). Slides: `documentation/slides/ICE354_slides.pptx`.
- Human test set: the freeze-and-evaluate pipeline is ready and tested (`scripts/freeze_human_test.py`,
  `experiments/run_human_eval.py`); it waits for the team's annotated sheets
  (`documentation/data_collection_protocol.md`, steps 7–8).
- Reproducibility check (2026-12-09): a fresh clone of commit 52af015 in a new venv installed cleanly, passed
  the tests, rebuilt identical corpus splits and reproduced the E4 rows for E1, E2 and gold NLU exactly. The
  DistilBERT row needs the trained model, which is not in the repository; recreate it with `run_stage4.py`.

The human-written test set (the primary benchmark) has not been collected, so no claim about
real-user performance can be made yet. See `documentation/00_audit_and_research_plan.md` for the audit, design
and roadmap.

## Layout
```
configs/ontology.yaml          intents, slots, canonical values (single source of truth)
src/fashion_nlu/
  schema/                      ontology loader; Pydantic records (annotation + API output)
  preprocessing/               offset-preserving normalisation, tokeniser, value normaliser
  data/                        JSONL I/O, span<->BIO, markup, generator, split, stats, validator,
                               human-sheet importer, inter-annotator agreement
  models/                      base interface, lexicon matcher, E1 rules, E2 classical (TF-IDF LR/SVM, CRF),
                               E3 joint transformer (intent + BIO slots)
  evaluation/                  metrics (intent, span F1, frame acc., ECE, bootstrap incl. template-level,
                               McNemar), experiment runner, dialogue evaluation
  dialogue/                    synthetic catalogue, dialogue state + reference resolver + executor, simulator
  api/                         service layer, FastAPI app, mirror page (mirror.html + static/: avatar, voice,
                               photo try-on), text chat page (chat.html)
  speech/                      speech-to-text wrapper (faster-whisper)          [demo layer]
  visual/                      procedural garment drawings of catalogue items  [demo layer]
  tryon/                       CatVTON try-on engine + GPU service             [demo layer, .venv-tryon]
configs/experiments/           baselines.yaml, transformers.yaml, e4_context.yaml
experiments/                   run_baselines / analyze_baselines / plot_baselines (Stage 3),
                               tune_transformers / run_stage4 / analyze_run / plot_stage4 (Stage 4),
                               run_e4 (Stage 5)
results/                       baselines/, stage4/, e4/: predictions, metrics, figures, RUN_LOG.md
data/catalog/                  synthetic catalogue used by the dialogue manager (not real products)
configs/corpus.yaml            corpus generation + split configuration (seeds)
scripts/                       build_corpus.py, build_schema_examples.py, export_json_schema.py,
                               sample_iaa_subset.py
data/raw/templates/            generator templates + fillers (AI-drafted; team review still open)
data/raw/human/                scenario cards and sheets for the human test set
data/raw/challenge/            supplied outside requests with our labels, and their provenance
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
# Stage 4 (GPU): CUDA build of torch, then transformers (see requirements-ml.txt)
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu126
# Stage 7 (API)
.venv\Scripts\python -m pip install -r requirements-api.txt
# Demo layers: voice input (+ models), and optionally photo try-on in a separate GPU env (requirements-tryon.txt)
.venv\Scripts\python -m pip install -r requirements-demo.txt
.venv\Scripts\python scripts\setup_demo_models.py --skip-tryon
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
# Stage 4: tune the learning rate on validation, then 5 seeds + one logged test evaluation
.venv\Scripts\python experiments\tune_transformers.py configs\experiments\transformers.yaml
.venv\Scripts\python experiments\run_stage4.py configs\experiments\transformers.yaml
.venv\Scripts\python experiments\analyze_run.py results\stage4\synthetic_v1 data\splits\synthetic_v1\test.jsonl synthetic_test
.venv\Scripts\python experiments\plot_stage4.py results\stage4\synthetic_v1 synthetic_test
# Stage 5: simulated dialogues, stateless vs stateful vs chained, clarification threshold
.venv\Scripts\python experiments\run_e4.py configs\experiments\e4_context.yaml
# Challenge set: already frozen and evaluated once (do not rerun to tune); extra breakdowns and the paper files:
.venv\Scripts\python experiments\analyze_challenge.py
#   (the two below need matplotlib, python-docx and, for the PDF, pywin32 + Microsoft Word)
python scripts\make_paper_figures.py
python scripts\build_paper.py
# Human test set (primary benchmark): freeze once, then evaluate every model once
.venv\Scripts\python scripts\freeze_human_test.py data\raw\human\annotation_final.csv
.venv\Scripts\python experiments\run_human_eval.py configs\experiments\human_eval.yaml
.venv\Scripts\python experiments\analyze_run.py results\human\human_test_v1 data\splits\human_test_v1\test.jsonl human_test
.venv\Scripts\python experiments\run_e4.py configs\experiments\e4_context_human.yaml
# The whole mirror, one command and one link: http://localhost:8000
#   (starts the photo try-on engine too if .venv-tryon exists; a phone camera joins through the page's QR code;
#    FASHION_NLU_MODEL=rules|transformer|<path>)
.venv\Scripts\python scripts\run_mirror.py
```

API: `GET /health`, `POST /nlp/understand` {text}, `POST /dialogue/turn` {text, session_id},
`POST /dialogue/undo`, `POST /dialogue/reset`; demo layers: `GET /catalog/{id}`, `GET /garment/{id}.png`,
`POST /speech/transcribe` (audio, consent), `GET /tryon/status`, `POST /tryon` (photo, item_id, consent).
Every try-on action carries a notice that the preview does not guarantee fit. Typing is always available as the
manual (non-voice) way to use the assistant.

## Privacy
The NLU experiments process text only. The laptop version's mirror page uses the microphone or a photo only after a consent dialog
(the server also refuses these requests without consent); audio and photos are processed in memory on this
computer, never stored and never sent to an external service, and no model is trained on them. No personal
images, audio or names are stored in `data/`. API sessions are held in memory only (item IDs and dialogue state)
and are dropped on reset or restart. Third-party model licences (CatVTON is CC BY-NC-SA 4.0, non-commercial) are
listed in `documentation/demo_integration.md`. See §14 of the plan for the full commitments.

On the demonstration website, body tracking runs in the browser and nothing is stored, but two kinds of data can leave
the device after consent: a phone camera's video travels encrypted to the mirror screen (directly, or as encrypted
pictures through a public message service), and the browser's speech recognition may send audio to the browser maker.
