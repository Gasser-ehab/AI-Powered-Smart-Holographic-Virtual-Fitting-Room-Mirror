# Project Audit and Technical Research & Implementation Plan

**Project:** AI-Powered Smart Holographic Virtual Fitting Room Mirror —
*A Context-Aware Conversational Fashion Assistant with Voice-Controlled Virtual Try-On*
**Course:** ICE 354 – Natural Language Processing, Faculty of Engineering, Suez Canal University
**Document status:** v0.1, written 2026-12-08, at the start of implementation. It contains **no experimental results**:
none exist yet. Every number below is a measured hardware fact, a planning target, or an explicitly labelled estimate.

---

## 1. Our understanding of the project

### 1.1 What the course asks for (source: `NLP_105906.pdf`)
A research-oriented NLP project with publication potential. The proposal/paper must contain: problem definition and
research gap; literature review with benchmark datasets and prior results; dataset description (source, size,
preprocessing, annotation, ethics); methodology (pipeline, feature extraction, model architecture, rationale);
experiments (baseline vs proposed, metrics, error analysis); results and discussion (comparison with existing work,
limitations); publication potential; deliverables (proposal PDF, IEEE/Springer paper, code + docs, slides).
All experiments must be reproducible and supported with code. Teams of 2–4. **Deadline listed: 17-12-2026.**
Graded on originality, depth, experimental design quality, technical accuracy, clarity, and publication potential.

### 1.2 What we intend to build (source: `Smart_Holographic_Virtual_Fitting_Room_Proposal.pdf`)
A web prototype in which a user speaks or types fashion requests to a 3D on-screen assistant (software "holographic"
styling, **no holographic hardware**), browses a catalogue, and previews garments on their own photo via a
pretrained virtual try-on (VTON) model.

**The research contribution is the NLP component**, not the try-on or avatar: a context-aware conversational
understanding module that maps utterances to structured fashion actions, carries state across turns, and resolves
references such as "the second one" or "something cheaper".

Research questions (from the proposal):
- **RQ1** How accurately can different NLP approaches identify intents in fashion-shopping requests?
- **RQ2** Does a transformer improve intent and slot extraction over rule-based and TF-IDF/SVM baselines?
- **RQ3** Does dialogue context improve resolution of follow-up requests ("try the other one")?
- **RQ4** What trade-offs exist between NLP accuracy, end-to-end task success, and latency?

### 1.3 Inconsistencies found in the proposal (to fix before the paper)
| Issue | Where | Resolution adopted here |
|---|---|---|
| `CHANGE_SIZE` appears in the example table (§6.2) but not in the intent list (§7.2) | §6.2 vs §7.2 | Fold into `CHANGE_ATTRIBUTE` with `ATTRIBUTE_TARGET=size` / a relative `SIZE` value. Keeps 8 intents. |
| `SMALL_TALK / HELP` is written as two names for one label | §7.2 | One label `SMALL_TALK_HELP` (greetings, help, unsupported requests). An `OUT_OF_SCOPE` split is a possible later extension. |
| Price is sometimes an intent (`FILTER_PRICE`) and sometimes a slot of a search | §6.2, App. A | Guideline rule: a request that introduces new garment attributes is `SEARCH_CLOTHING` with price slots; a request that only changes the price of the current results is `FILTER_PRICE`. |
| "Try the second one" vs "Not that one, the first" both use a position | App. A | Verb decides: try/see it on me → `TRY_ON_ITEM`; choose/open/that one → `SELECT_ITEM`. |

---

## 2. Actual current state of the repository (audited 2026-12-08)

| Item | Finding |
|---|---|
| Files | Only the two reference PDFs. **No source code, data, models, configs, notebooks or tests.** |
| Version control | Not a git repository. |
| Python | 3.11.9 (default) and 3.13 installed. 3.11 is the better choice: widest PyTorch/Transformers wheel support. |
| Installed ML libs (3.11) | numpy 2.4.3, pandas 3.0.2, scikit-learn 1.8.0, scipy 1.17.1, matplotlib 3.10.9, jsonschema 4.26.0, **torch 2.11.0+cpu** |
| Not installed | transformers, datasets, seqeval, fastapi, pydantic, pytest, faster-whisper |
| GPU | NVIDIA GeForce RTX 4060 Laptop, **8 GB VRAM**, driver 560.94, CUDA 12.6 capable |
| GPU usable by PyTorch? | **No.** The installed torch build is CPU-only (`torch.cuda.is_available() == False`). A CUDA build must be installed in a project virtual environment. |
| CPU / RAM / disk | Intel i7-13620H, 15.7 GB RAM, ~405 GB free |
| Node.js / npm | **Not installed** (required later for the React frontend). |

## 3. What is already implemented
Nothing beyond the written proposal. The proposal is a plan; no component described in it exists in code.

## 4. What is missing (everything), grouped
- **Essential NLP (research core):** annotation schema/ontology, annotation guidelines, dataset, splits, preprocessing,
  rule baseline, classical ML baselines, transformer models, confidence/clarification, dialogue state tracker,
  reference resolution, action generation, evaluation harness, experiment scripts, results, plots, tests, `/nlp/understand` API.
- **Supporting (needed for task-success evaluation):** small synthetic catalogue with structured attributes.
- **Optional / integration:** FastAPI orchestration beyond NLP, React UI, speech (STT/TTS), 3D avatar, VTON, PostgreSQL.
- **Writing:** literature review, final proposal PDF, IEEE paper, slides, dataset card.

---

## 5. Recommended NLP architecture

```
text (keyboard or STT transcript)
  │
  ▼
[1] Normalisation ──── Unicode NFKC, lower-case, quote/dash unification, whitespace; keeps a char-offset map
  │                     back to the original text so spans stay aligned.
  ▼
[2] Tokenisation ───── offset-preserving tokens ("T-shirt", "don't" stay one token)
  │
  ├─▶ [3] Intent classifier ──► intent + probability distribution
  ├─▶ [4] Slot tagger (BIO) ──► spans (label, text, offsets)
  │        └─ value normaliser (ontology lexicon) ──► canonical values ("tee"→t-shirt, "1k LE"→1000 EGP)
  ▼
[5] Confidence estimation ─ calibrated max-probability (temperature scaling on validation set)
  ▼
[6] Dialogue state tracker ─ displayed results, active item, selected item, accumulated constraints,
  │                          stated preferences, turn history
  ▼
[7] Reference resolver ─── position ("the second one"), deixis ("it", "this one"), "the other one",
  │                          category reference ("these jeans") → catalogue item IDs, or a clarification
  ▼
[8] Action generator ───── typed action frame: SEARCH / FILTER / TRY_ON / SELECT / COMPARE / MODIFY /
  │                          RECOMMEND / RESPOND / CLARIFY
  ▼
[9] Response generator ─── template-based text (deterministic, measurable); optional LLM rephrasing later
```

Design principles:
- **Two-layer slot representation**: surface *spans* (evaluated with entity-level F1) and *canonical values*
  (what the backend consumes). This separates "did we find the words" from "did we understand them".
- **Single ontology file** (`configs/ontology.yaml`) is the source of truth for intents, slots, value lexicons,
  and intent↔slot compatibility. Models, validator, rule baseline and API all read it.
- **NLU is stateless; the dialogue manager owns state.** This lets RQ3 be tested as a clean ablation
  (same NLU, with vs without state / with vs without context features).
- **Clarify rather than guess**: low calibrated confidence, unresolved reference, or a missing required slot
  produces a `CLARIFY` action.

### Proposed API (to be finalised in the API stage)
- `POST /nlp/understand` — `{text, session_id?, use_context?}` → `{intent, confidence, intent_top_k, slots[], needs_clarification, clarification_reason, model_version}` (stateless NLU, optional context features).
- `POST /dialogue/turn` — `{text, session_id}` → NLU result + resolved action frame + `resolved_item_ids` + `response_text` (stateful).
- `DELETE /dialogue/session/{id}` — user-controlled reset/deletion (privacy requirement).
All payloads defined as Pydantic models; errors as RFC 7807-style JSON.

---

## 6. Recommended models and why

| Exp. | Model | Why it fits this project | Cost on our hardware |
|---|---|---|---|
| **E1** | Rules: keyword/regex intent rules + ontology-lexicon (gazetteer) slot matcher | Required baseline; transparent; shows how far a lexicon gets us; zero training data. | Negligible |
| **E2a** | TF-IDF (word 1–2-grams **+ char 2–5-grams**) + Logistic Regression | Strong, well-understood text-classification baseline; char n-grams give robustness to spelling variants ("tshirt", "colour"). LR gives probabilities for calibration. | Seconds, CPU |
| **E2b** | TF-IDF + linear SVM | Classic strong baseline for short-text classification; required by brief. | Seconds, CPU |
| **E2c** | Linear-chain CRF with hand-crafted token features (slots) | The classical baseline for slot filling; without it, the slot task has no non-neural baseline beyond rules. | Seconds–minutes, CPU |
| **E3a** | DistilBERT-base-uncased, joint intent + BIO slot heads (JointBERT-style) | ~66M params; fast inference matters for a voice loop (RQ4); fits 8 GB VRAM easily. | Expected minutes per run on the RTX 4060 (to be measured) |
| **E3b** | BERT-base-uncased, same joint architecture | Reference transformer used in the joint IC/SF literature (Chen et al., 2019); tests whether the bigger model is worth its latency. | Expected minutes per run (to be measured) |
| E3c *(optional)* | Frozen sentence-embedding model + LR | Cheap middle ground between TF-IDF and fine-tuning; informative for small data. | Minutes |
| **E4** | Best E3 model + dialogue state tracker + reference resolver; **ablation** of context features (previous intent, #results shown, active item category) appended to the transformer input | Directly answers RQ3. | As E3 |
| E5 *(optional)* | Zero/few-shot instruction-tuned LLM | Contemporary comparison point. Only if reproducibility (fixed model version, prompts saved) and cost permit. Must not replace E1–E4. | Varies |

Why not the largest model: the dataset will be small (thousands, not millions, of utterances), utterances are short
(≈3–15 tokens), the system is interactive, and we have one 8 GB laptop GPU. Larger models are expected to give
diminishing returns on short, closed-domain commands while increasing latency and overfitting risk — this expectation is
itself tested by comparing E3a vs E3b, rather than assumed.

Transformers will be run with **≥5 random seeds**; we report mean ± std, because small test sets make single-seed
differences unreliable.

---

## 7. Dataset strategy

### 7.1 Public datasets investigated (verified in this session)
| Dataset | Domain fit | Usable as | Licence |
|---|---|---|---|
| **SIMMC 2.0** (Kottur et al., EMNLP 2021) — ~11K task-oriented dialogues, 117K utterances, shopping domain (fashion + furniture), multimodal coreference & dialogue-state annotations | High: real fashion-shopping phrasing, multi-turn, references to displayed items | **Out-of-distribution test set** after re-annotating a sample of fashion user turns into our schema; source of reference-resolution phenomena | Reported CC-BY-NC-SA-4.0 (by the original SIMMC repo and a third-party paper). **Must confirm from the `facebookresearch/simmc2` LICENSE file before use.** Non-commercial academic use appears compatible. |
| **MMD** (Saha, Khapra, Sankaranarayanan, AAAI 2018) — ~150K fashion shopper–agent sessions | Medium: fashion domain, but built from expert-designed state paths (84 states), not free user requests | Literature comparison; possible extra paraphrase source | To check |
| **Fashion IQ** (Wu et al., CVPR 2021) — human-written *relative* captions between garment images | Medium: realistic language for attribute change ("darker", "longer sleeves") | Inspiration / OOD probes for `CHANGE_ATTRIBUTE` | To check |
| SNIPS, ATIS, CLINC150, MASSIVE (general IC/SF benchmarks) | Low: no fashion try-on intents | Method references; possible pre-fine-tuning | Various |

**Conclusion:** no public dataset matches our 8 intents + try-on/compare/position-reference actions. We will build a
**documented, team-created corpus** in our schema, and use SIMMC 2.0 (licence permitting) as an independent,
non-team-written test set. This is the honest answer to "does it generalise beyond our own writing style?".

### 7.2 Corpus design (planning targets, not achieved numbers)
- Single-turn: target ≈1,500–2,500 utterances, ≥150 per intent, with variation types tagged
  (`short_command`, `polite`, `paraphrase`, `misspelling`, `price_expression`, `ambiguous`, `multi_intent`).
- Multi-turn: target ≈100–200 dialogues of 3–7 turns over a synthetic catalogue, with gold system state and gold
  resolved item IDs per turn (needed for reference-resolution accuracy and task success).
- **Provenance per example** (`meta.source`): `team_written`, `template_generated`, `llm_paraphrase`,
  `simmc2_reannotated`, `user_study` (only with consent). Results are always reported per source.
  Nothing generated is ever described as real user data.
- **Leakage control**: every example carries a `paraphrase_group` (and `template_id` if templated); splits are
  **group-aware** (a group lives in exactly one split), then a near-duplicate check (char-n-gram cosine above a
  threshold) across splits is run and reported.
- Split: 70/15/15 train/val/test, stratified by intent, fixed seed; the test set is frozen before any model tuning.
- **Inter-annotator agreement**: two team members independently annotate a ≥200-utterance subset;
  Cohen's κ for intents, span-level F1 between annotators for slots; disagreements adjudicated and the guidelines
  updated (versioned).

---

## 8. Experimental design
- Same frozen test set(s) for all models: `test_team` (in-distribution), `test_ood` (SIMMC re-annotated, if licensed),
  `test_dialogue` (multi-turn).
- Hyper-parameters tuned on validation only. Seeds fixed and logged; every run writes a JSON with config, git hash,
  library versions, hardware, metrics.
- Significance: McNemar's test between intent classifiers; bootstrap 95% CIs for macro-F1 and slot F1.
- E4 ablation table: {no context, state tracker only, state tracker + context features} × {rule NLU, best classical, best transformer}.
- Robustness probes: misspelling-perturbed copy of the test set; optionally ASR-transcribed test audio (WER reported).
- Error analysis categories: ambiguous language, unseen wording, incorrect slot extraction, context failure,
  reference-resolution failure, speech-transcription error.

## 9. Evaluation metrics
| Component | Metrics |
|---|---|
| Intent | Accuracy, macro-P/R/F1, per-class report, confusion matrix, **ECE (calibration)** |
| Slots | Entity-level P/R/F1 (seqeval-style, exact span + label), per-slot F1, **canonical-value accuracy** |
| Joint | **Semantic-frame accuracy** (intent and all slots correct) — standard in joint IC/SF work |
| Dialogue | Task success rate, reference-resolution accuracy, clarification rate, *unnecessary* vs *necessary* clarification |
| Confidence | Risk–coverage curve: error rate of executed actions vs fraction executed without clarification |
| Speech (optional) | WER, transcription latency |
| System | NLP latency (p50/p95, CPU and GPU), component latency, end-to-end latency |

## 10. Hardware and dependency requirements
- NLP research core runs fully on this laptop. Needed: project venv on Python 3.11, **CUDA build of PyTorch** (cu12x
  wheel), `transformers`, `datasets`, `accelerate`, `seqeval`, `sklearn-crfsuite` (verify maintenance at install),
  `pydantic`, `pyyaml`, `pytest`, `fastapi`, `uvicorn`, `matplotlib`.
- Speech (optional): `faster-whisper` small/base models should fit 8 GB (to be measured).
- VTON (optional): IDM-VTON and CatVTON are both distributed under **CC BY-NC-SA 4.0** (non-commercial, share-alike —
  acceptable for a course project, must be attributed and documented). A community port of IDM-VTON states ≥16 GB VRAM
  (not an official figure) — **likely infeasible on our 8 GB GPU**; CatVTON is the lighter candidate but its memory
  use on our GPU must be measured before committing.
- Frontend (optional): Node.js LTS must be installed.

## 11. Technical risks
| Risk | Severity | Mitigation |
|---|---|---|
| **Deadline: 17-12-2026 is 9 days away.** If it covers the full paper, not only the proposal, scope must shrink to the NLP core. | **Critical** | NLP-first roadmap below; optional modules dropped first. |
| Team-written data inflates scores (models learn the authors' style/templates) | High | Group-aware splits, near-duplicate audit, OOD test set from SIMMC 2.0, per-source reporting. |
| Label ambiguity (SELECT vs TRY_ON, SEARCH vs FILTER_PRICE vs CHANGE_ATTRIBUTE) | High | Decision rules in guidelines, IAA measurement, `ambiguous` flag. |
| Small test set → unstable comparisons | High | Multiple seeds, bootstrap CIs, McNemar. |
| Over-claiming novelty | Medium | Literature review before any gap/novelty claim. |
| GPU not usable (CPU-only torch) | Medium | Install CUDA wheel in venv (stage 3). |
| VTON VRAM / licence | Medium (optional module) | Measure CatVTON; fallback: pre-rendered try-on examples in the demo, clearly labelled. |

## 12. Prioritised roadmap

**Essential NLP (research core)**
1. **Stage 1 — Schema & data foundation** *(starting now)*: project skeleton, ontology, record schema, annotation
   guidelines v0.1, normalisation, offset tokeniser, span↔BIO conversion, value normaliser, dataset validator, unit tests.
2. **Stage 2 — Corpus**: synthetic catalogue; team-written utterances + controlled templating; multi-turn dialogues;
   IAA subset; group-aware splits; leakage audit; dataset card with real statistics.
3. **Stage 3 — Baselines (E1, E2)**: rule system, TF-IDF+LR/SVM, CRF; evaluation harness; first real results.
4. **Stage 4 — Transformers (E3)**: CUDA env; joint DistilBERT/BERT; 5 seeds; calibration.
5. **Stage 5 — Dialogue (E4)**: state tracker, reference resolver, action generator, clarification policy; ablations.
6. **Stage 6 — Analysis & writing**: error analysis, plots, literature review, paper, slides.
7. **Stage 7 — NLP API**: FastAPI `/nlp/understand`, `/dialogue/turn`, tests.

### 12.1 Compressed schedule — all deliverables due 17-12-2026 (confirmed by the team on 2026-12-08)

| Date | Engineering (in repo) | Team (humans only — cannot be delegated) |
|---|---|---|
| Dec 8–9 | Stage 2: template corpus, group-aware split, leakage audit, statistics | **Write the human test set** (`documentation/data_collection_protocol.md`); review the drafted templates |
| Dec 9–10 | Stage 3: rule baseline, TF-IDF + LR/SVM, CRF, evaluation harness | Annotate the human set; double-annotate the IAA subset |
| Dec 10–11 | Stage 4: CUDA PyTorch, DistilBERT / BERT joint models, 5 seeds | Literature review (verify DOIs) |
| Dec 11–12 | Stage 5: dialogue state tracker, reference resolver, dialogue simulator, E4 ablation | Write ~30 human multi-turn dialogues |
| Dec 12–13 | Stage 7: FastAPI `/nlp/understand`, `/dialogue/turn`; minimal text-chat demo page | Paper: introduction, related work, dataset sections |
| Dec 13–15 | Error analysis, plots, significance tests | Paper: method, results, discussion; slides |
| Dec 16 | Clean-machine reproducibility run, final checks | Rehearse the demo |
| Dec 17 | Submission | Submission |

Consequences: the React UI, speech, the 3D avatar and VTON are **stretch goals**. They are started only if Stages 2–5 finish
on time. The demo falls back to a text chat page served by FastAPI (no Node.js needed). This must be stated in the paper as a
scope decision.

**Optional (only after the core is evaluated)**
8. React/TypeScript UI with manual (non-voice) control.
9. Speech: faster-whisper STT + TTS, WER on a small consented recording set.
10. 3D avatar (Three.js).
11. VTON integration (CatVTON if it fits 8 GB).
12. PostgreSQL (a JSON catalogue is sufficient for the research prototype).

*Status update 2026-12-09 (the plan above is kept as written):* 8 is covered by a plain HTML/JS mirror page instead
of React (typing is the manual control); 9 has STT only (faster-whisper base.en, CPU), no TTS, and the WER study on
consented recordings was **not** done; 10 is done as a procedural Three.js hologram; 11 is done with CatVTON on the
8 GB GPU in a separate service (peak 4.56 GB), with a SegFormer mask instead of DensePose/SCHP; 12 was not needed.
None of 8–11 is evaluated. See `documentation/demo_integration.md`.

---

## 13. Literature

### 13.1 Verified in this session (existence, authors, venue checked against the source page)
| Title | Authors | Year | Venue | Link | Contribution | Relevance |
|---|---|---|---|---|---|---|
| BERT for Joint Intent Classification and Slot Filling | Qian Chen, Zhu Zhuo, Wen Wang | 2019 | arXiv preprint | https://arxiv.org/abs/1902.10909 | Joint BERT model for intent + slots; gains on SNIPS/ATIS in intent acc., slot F1, frame accuracy | Template for our E3 architecture and the frame-accuracy metric |
| SIMMC 2.0: A Task-oriented Dialog Dataset for Immersive Multimodal Conversations | Satwik Kottur, Seungwhan Moon, Alborz Geramifard, Babak Damavandi | 2021 | EMNLP 2021, pp. 4903–4912 | https://aclanthology.org/2021.emnlp-main.401 | 11K shopping dialogues grounded in scenes; coreference and DST tasks | Closest public resource; OOD test source; reference-resolution framing |
| Towards Building Large Scale Multimodal Domain-Aware Conversation Systems (MMD) | Amrita Saha, Mitesh Khapra, Karthik Sankaranarayanan | 2018 | AAAI 2018 | https://ojs.aaai.org/index.php/AAAI/article/view/11331 | 150K fashion shopper–agent sessions | Fashion conversational dataset in related work |
| Fashion IQ: A New Dataset Towards Retrieving Images by Natural Language Feedback | Hui Wu, Yupeng Gao, Xiaoxiao Guo, Ziad Al-Halah, Steven Rennie, Kristen Grauman, Rogerio Feris | 2021 | CVPR 2021, pp. 11307–11317 | https://openaccess.thecvf.com/content/CVPR2021/html/Wu_Fashion_IQ_A_New_Dataset_Towards_Retrieving_Images_by_Natural_CVPR_2021_paper.html | Relative-caption fashion retrieval dataset; dialogue-based retriever | Language of attribute change; conversational fashion retrieval |
| A survey of joint intent detection and slot-filling models in NLU | H. Weld, X. Huang, S. Long, J. Poon, S. C. Han | 2021 (arXiv) | arXiv; journal version to be confirmed | https://arxiv.org/abs/2101.08091 | Survey of joint IC/SF models | Background for methodology |
| A Survey of Intent Classification and Slot-Filling Datasets for Task-Oriented Dialog | S. Larson, K. Leach | 2022 | arXiv | https://arxiv.org/abs/2207.13211 | Survey of IC/SF datasets | Justifies "no fashion IC/SF dataset" claim (still to be checked against its contents) |
| CatVTON: Concatenation Is All You Need for Virtual Try-On with Diffusion Models | (authors to be recorded from paper) | 2025 | ICLR 2025 | https://arxiv.org/abs/2407.15886 | Lightweight diffusion VTON | Candidate try-on module; CC BY-NC-SA 4.0 |
| IDM-VTON: Improving Diffusion Models for Authentic Virtual Try-on in the Wild | (authors to be recorded from paper) | 2024 | ECCV 2024 | https://arxiv.org/abs/2403.05139 | Diffusion VTON | Candidate try-on module; CC BY-NC-SA 4.0 |

### 13.2 Well-known works to cite, **not yet re-verified in this session** (DOIs to be collected in Stage 6)
BERT (Devlin et al., NAACL 2019); DistilBERT (Sanh et al., 2019); Snips benchmark (Coucke et al., 2018);
ATIS (Hemphill et al., 1990); CLINC150 out-of-scope intent dataset (Larson et al., EMNLP 2019); MASSIVE
(FitzGerald et al., ACL 2023); On Calibration of Modern Neural Networks (Guo et al., ICML 2017); Whisper (Radford et al.,
ICML 2023); original SIMMC (Moon et al., 2020, arXiv:2006.01460).

### 13.3 Our hypotheses (not literature findings)
- H1: Context features + an explicit state tracker improve reference-resolution accuracy and task success on
  multi-turn dialogues relative to context-free NLU (RQ3).
- H2: On short closed-domain commands, DistilBERT is within a small margin of BERT-base at lower latency (RQ2/RQ4).
- H3: Calibrated confidence thresholds reduce wrong executed actions at an acceptable clarification rate.
- Potential gap (unverified): unified, evaluated language-to-action pipelines for *try-on* interaction are rarely
  reported. This must be checked against the literature before it is claimed.

## 14. Privacy and ethics commitments (carried into every stage)
No camera/microphone processing without explicit consent; no storage of images/audio by default; no training on
personal images; no inference of sensitive attributes (the schema deliberately has no gender/body/ethnicity slots;
a user-*stated* target group may be added later only as a user-provided filter); a full manual (keyboard/click)
alternative; every interpretation is shown to the user and correctable; try-on output is labelled as a
visualisation, not a fit or size guarantee; all dataset licences recorded in the dataset card.

---
Sources consulted for §7 and §13.1:
[SIMMC 2.0 (ACL Anthology)](https://aclanthology.org/2021.emnlp-main.401) ·
[SIMMC 2.0 data README](https://github.com/facebookresearch/simmc2/blob/main/data/README.md) ·
[MMD (AAAI)](https://ojs.aaai.org/index.php/AAAI/article/view/11331) ·
[Fashion IQ (CVF)](https://openaccess.thecvf.com/content/CVPR2021/html/Wu_Fashion_IQ_A_New_Dataset_Towards_Retrieving_Images_by_Natural_CVPR_2021_paper.html) ·
[JointBERT (arXiv)](https://arxiv.org/abs/1902.10909) ·
[Weld et al. survey (arXiv)](https://arxiv.org/abs/2101.08091) ·
[Larson & Leach survey (arXiv)](https://arxiv.org/abs/2207.13211) ·
[CatVTON (arXiv)](https://arxiv.org/abs/2407.15886) ·
[CatVTON HF model card (licence)](https://huggingface.co/camenduru/CatVTON/blob/main/README.md) ·
[IDM-VTON repository](https://github.com/yisol/IDM-VTON) ·
[ComfyUI-IDM-VTON (VRAM note)](https://github.com/TemryL/ComfyUI-IDM-VTON)
