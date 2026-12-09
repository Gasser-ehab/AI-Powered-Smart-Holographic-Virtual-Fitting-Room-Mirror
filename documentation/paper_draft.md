# Context-Aware Conversational Understanding for a Virtual Fitting-Room Assistant

*Draft paper (IEEE conference structure). ICE 354 Natural Language Processing, Faculty of Engineering,
Suez Canal University. Authors: [team names]. Status: 2026-12-09.*

> **Draft rules.** Every number comes from a file under `results/` (path given next to each table).
> Sections marked **[PENDING]** wait for work that has not been done: the human-written test set and
> BERT-base (E3b, not run: no GPU in time). Nothing in those sections may be filled in by hand.

---

## Abstract

Shoppers using a virtual fitting-room mirror talk in short, context-dependent commands: "show me black
shirts", "try the second one", "in red", "something cheaper". We frame the language side of such a system as
three tasks: intent classification over 8 shopping intents, slot filling over 15 slot types with canonical
values, and dialogue-state-based resolution of references to items on screen. We release an ontology,
annotation guidelines, and a template-generated English corpus of 1,629 annotated utterances, split by
template so that every test utterance comes from wording never seen in training. On this synthetic test set, a
hand-written rule baseline reaches 0.949 intent accuracy and 0.969 slot F1. TF-IDF classifiers with a CRF slot
tagger reach 0.791–0.819 intent accuracy and 0.977 slot F1. A joint DistilBERT model (5 seeds) reaches
0.872 ± 0.020 intent accuracy but only 0.911 slot F1. Because errors cluster by template, we report
template-level bootstrap intervals. Under them, DistilBERT improves intent accuracy over TF-IDF + LR, is worse
than the CRF on slots (mainly rare, lexicon-driven slots), and shows no distinguishable difference in
full-frame accuracy. The rule baseline, which shares an author with the templates, stays ahead on intent. In 300 simulated dialogues (1,652 turns) built from
held-out utterances, 65% of turns cannot be executed without dialogue context. A state tracker with a reference
resolver executes 84–92% of all turns correctly from NLU predictions (100% from gold NLU). Whole-dialogue
success, however, falls to 0.39–0.65 as single-turn errors compound. A confidence threshold for asking
clarification questions was not selected on validation for the TF-IDF models, and the threshold selected for
DistilBERT lowered its test utility. [PENDING: results on the human-written
test set.] All synthetic data and its limits are documented. No claim is made about real
users until the human test set is evaluated.

## 1. Introduction

A voice- or text-driven fitting-room mirror must turn a request into an executable action: which garments to
show, which one to render on the user's photo, which attribute to change. Most requests depend on what is on
screen ("the second one", "it", "these jeans") or on the previous request ("cheaper"). They cannot be
understood in isolation. Our research questions (from the project proposal):

- **RQ1** How accurately can different NLP approaches identify intents in fashion-shopping requests?
- **RQ2** Does a transformer improve intent and slot extraction over rule-based and TF-IDF/SVM baselines?
- **RQ3** Does dialogue context improve the resolution of follow-up requests?
- **RQ4** What are the trade-offs between NLP accuracy, end-to-end task success and latency?

Contributions: (1) a fashion-shopping NLU ontology (8 intents, 15 slots, canonical values, relative values,
roles, context phenomena) with annotation guidelines; (2) an annotated, template-split corpus with a
leakage audit and full provenance; (3) a shared evaluation protocol: character-offset span F1, semantic-frame
accuracy, template-level bootstrap and calibration; (4) a deterministic dialogue manager and a dialogue simulator
that score end-to-end task success, reference resolution and clarification; (5) a comparison of rule-based,
classical and transformer models under this protocol.

## 2. Related work

**Joint intent detection and slot filling.** Chen, Zhuo and Wang (2019) fine-tune BERT (Devlin et al., 2019)
jointly for intent classification and slot filling and report gains in intent accuracy, slot F1 and
sentence-level semantic-frame accuracy. Weld et al. (2021) survey joint models. Larson and Leach (2022) survey
intent-classification and slot-filling datasets for task-oriented dialogue. DistilBERT (Sanh et al., 2019) is a
smaller distilled BERT that we use as the efficient transformer.

**Fashion and shopping dialogue.** SIMMC 2.0 (Kottur et al., 2021) provides about 11K shopping dialogues
(fashion and furniture) with multimodal coreference and dialogue-state annotation. MMD (Saha, Khapra and
Sankaranarayanan, 2018) provides about 150K fashion shopper–agent sessions built from expert-designed state
paths. Fashion IQ (Wu et al., 2021) collects human-written relative captions between garment images ("darker",
"longer sleeves"), the kind of language our `CHANGE_ATTRIBUTE` intent covers.

**Virtual try-on.** Diffusion-based try-on models such as IDM-VTON (ECCV 2024) and CatVTON (ICLR 2025) render
garments on a person image. Both are released under CC BY-NC-SA 4.0. Try-on is an integration layer in our
system and not part of this paper's evaluation; our demo uses CatVTON (§5, *System integration*).

*Positioning (to be checked against the surveys above before submission):* we did not find a public dataset
that annotates single-turn fashion try-on commands with intents, slots, canonical values and expected actions.
This is a statement about our search, not a verified research gap.

## 3. Task and ontology

**Intents (8):** SEARCH_CLOTHING, TRY_ON_ITEM, CHANGE_ATTRIBUTE, FILTER_PRICE, RECOMMEND_OUTFIT,
COMPARE_ITEMS, SELECT_ITEM, SMALL_TALK_HELP. **Slots (15):** CATEGORY (roles base/target), COLOR, STYLE, SIZE,
MATERIAL, PATTERN, SEASON, OCCASION, PRICE_MIN, PRICE_MAX, PRICE_RELATIVE, ITEM_POSITION, ITEM_REFERENCE,
ATTRIBUTE_TARGET, PREFERENCE. Each slot has canonical values with synonyms. Some have relative values ("darker",
"a size up"). Prices normalise to {amount, currency} with EGP as the default.

Two decision rules from the guidelines resolve ambiguities in the original proposal. A request that introduces
new garment attributes is a SEARCH with price slots, while one that only changes the price of what is shown is
FILTER_PRICE. "Try/see it on me" is TRY_ON, while "choose/open/that one" is SELECT. Every utterance maps
deterministically to a catalogue-independent action frame (type, constraints, symbolic targets such as
`position 2` or `current item`), which the dialogue manager resolves to item IDs.

(Source: `configs/ontology.yaml`, `documentation/annotation_guidelines.md`.)

## 4. Data

**synthetic_v1** (source: `documentation/dataset_card.md`). 273 markup templates over 8 intents were
drafted by an AI assistant and filled from the ontology lexicon. Augmentations include polite forms (p=0.25),
one keyboard typo (0.08) and ASR-style lower-case without punctuation (0.15). A plausibility filter and a
price-consistency check are applied. Gold spans, values, context phenomena and action frames are known by
construction, and the validator reports 0 errors and 0 warnings. **None of these utterances are real user
data.**

Splits are grouped by template and stratified by intent: train 1,116 / validation 250 / test 254 utterances
from 185 / 45 / 42 templates. A character n-gram leakage audit (TF-IDF cosine ≥ 0.90 to any training
utterance) removed 8 validation and 1 test utterance. Test intent counts: SEARCH 42, CHANGE 37, RECOMMEND 37,
COMPARE 34, FILTER 30, SELECT 30, TRY_ON 30, SMALL_TALK 14.

**human_test_v1 [PENDING].** Team members write requests from 35 situation cards without seeing the
templates, annotate them under the same guidelines, and measure inter-annotator agreement (Cohen's kappa and
span F1) on at least 40% of the set (`documentation/data_collection_protocol.md`). This is the primary
benchmark.

## 5. Methods

- **E1 rule baseline.** A longest-match gazetteer over the ontology lexicon with price, ordinal and size
  patterns and context filters (e.g. "this" before an attribute noun is not an item reference). Intent comes
  from ordered keyword rules that encode the guideline decision rules. There is no confidence output.
- **E2 classical.** TF-IDF (word 1–2-grams + character 2–5-grams) with logistic regression (E2a) or a linear
  SVM with sigmoid calibration (E2b). C is tuned on validation macro-F1. Slots come from a linear-chain CRF with
  lexical, shape, ±2 window and lexicon-match features (c1/c2 tuned on validation span F1).
- **E3 joint transformer.** DistilBERT (E3a; BERT-base, E3b, is configured but was not run), an intent head on the first
  token, and a BIO slot head on the first sub-token of each word of our tokenizer, so spans map back to exact
  character offsets. The loss is intent cross-entropy plus slot cross-entropy. Training uses AdamW with linear
  warm-up and decay and early stopping on mean(validation intent macro-F1, slot F1). The learning rate is chosen
  on validation from {2e-5, 5e-5, 1e-4} with seed 0 (chosen: 1e-4, the grid's upper edge), and we train 5
  seeds (batch 16, ≤ 20 epochs, patience 4). Training ran on CPU.
- **Shared post-processing.** All models fill span values with the same ontology value normaliser, so value
  accuracy differences come only from span detection. SMALL_TALK_HELP predictions carry no slots.
- **E4 dialogue manager.** The state holds displayed results, the active item, try-on history, the last
  comparison, the last search constraints and the requested size. The resolver maps positions, deixis ("it",
  "the other one", "the previous one", "them") and base-garment categories to items. A reference fails if the
  named category does not match ("the second dress" when shoes are shown). A deterministic executor runs each
  frame on a synthetic catalogue of 480 items and returns a canonical outcome (results shown, item tried on,
  variant chosen, ...). A clarification policy asks instead of acting when a reference cannot be resolved or
  intent confidence is below a threshold τ, with τ tuned on validation dialogues.
- **System integration (demonstration only, not evaluated).** The NLU and dialogue manager are served by an HTTP
  API behind a smart-mirror web page. Voice commands are transcribed locally with Whisper base.en (Radford et al.,
  2022) through faster-whisper and then take the same path as typed text, so the transcript is visible and can be
  corrected. A procedural 3D hologram mannequin (Three.js) shows the category, colour and pattern of the active
  item. Optional photo try-on runs CatVTON on a GPU in a separate service, with the repaint region taken from a
  SegFormer clothes parser (Xie et al., 2021) instead of CatVTON's DensePose/SCHP masks; the garment inputs are
  procedural drawings of the synthetic catalogue. Camera and microphone use require consent, and nothing is
  stored. Details, licences and single-run timings (about 25 s per try-on image at 20 denoising steps on a laptop GPU, about 1.3 s per
  short voice command on CPU) are in `documentation/demo_integration.md`.

## 6. Experimental setup

**Metrics.** Intent: accuracy, macro-F1, per-class F1, confusion matrix, expected calibration error (ECE).
Slots: entity-level micro P/R/F1 with exact character spans (equivalent to strict seqeval matching), and
canonical-value accuracy on matched spans. Joint: semantic-frame accuracy (intent and the full span set
correct). Latency: batch-size-1 wall-clock per utterance on the development machine. Dialogue: turn task
success (the executed outcome equals the gold outcome), reference-resolution accuracy, clarification rate,
wrong-action rate, and whole-dialogue success.

**Protocol.** Models are trained on train and tuned on validation. The test split was not inspected during
development and every test evaluation is logged (`results/*/RUN_LOG.md`).

**Statistics.** Utterances from one template share wording, and their errors are correlated (§7.2). We
therefore report a **template-level cluster bootstrap** (2,000 resamples) and paired template-level
differences. In dialogue experiments we resample whole dialogues.

**Dialogue simulation.** 300 test dialogues (1,652 turns, seed 2) and 150 validation dialogues (798 turns,
seed 1) were generated by a seeded random walk over next intents. Each turn is a real annotated utterance from
the matching split. A turn is accepted only if its gold frame executes in the current gold state, so
references are always resolvable in the gold run. The transition weights are hand-written.

## 7. Results

### 7.1 Single-turn NLU on the synthetic test set (`results/stage4/synthetic_v1/`)

| Model | Intent acc. | Macro-F1 | Slot F1 | Frame acc. | ECE | Latency median (ms) |
|---|---|---|---|---|---|---|
| E1 rules | 0.949 | 0.946 | 0.969 | 0.870 | – | 0.34 |
| E2a TF-IDF+LR / CRF | 0.791 | 0.778 | 0.977 | 0.744 | 0.057 | 4.1 |
| E2b TF-IDF+SVM / CRF | 0.819 | 0.816 | 0.977 | 0.768 | 0.123 | 14.2 |
| E3a DistilBERT (mean ± sd, 5 seeds) | 0.872 ± 0.020 | 0.875 ± 0.021 | 0.911 ± 0.003 | 0.750 ± 0.026 | 0.100 | 15.6–16.6 |
| E3b BERT-base | not run (CPU only; see Limitations) | | | | | |

Template-level 95% CIs for intent accuracy: E1 0.889–0.987, E2a 0.662–0.905, E2b 0.695–0.924. Paired
differences: E1 − E2a = +0.157 [0.051, 0.278] and E1 − E2b = +0.130 [0.029, 0.246] in intent accuracy.
Slot F1 (−0.008 [−0.037, 0.009]) and frame accuracy (E1 − E2a +0.126 [−0.024, 0.263]) are not
distinguishable, and neither is LR vs SVM. E3a (seed-averaged; CIs: intent [0.767, 0.957], slot F1
[0.838, 0.969], frame [0.629, 0.865]): E3a − E2a = +0.080 [0.005, 0.170] in intent accuracy, but
−0.066 [−0.134, −0.012] in slot F1; E3a − E2b = +0.053 [−0.016, 0.131] in intent accuracy; frame-accuracy
differences to both E2 models include 0; E1 − E3a = +0.077 [0.013, 0.155] in intent accuracy. The
transformer's slot deficit is concentrated in rare, lexicon-driven labels (seed 0 vs. the CRF: PRICE_RELATIVE
0.00 vs 0.80 on 3 spans, PATTERN 0.25 vs 1.00 on 6, PRICE_MIN 0.54 vs 0.94 on 18, ITEM_REFERENCE 0.80 vs 0.98 on
58). Across seeds, intent accuracy ranges 0.839–0.890, a spread larger than the E3a–E2b gap.

*Note.* This table is the second (and last) evaluation of the synthetic test set. The first (Stage 3) found a
shared value-normalisation error ("these/those"); after the fix, E2 value accuracy rose from 0.979 to 1.000 and
no other baseline number changed. Latencies are batch-1 CPU medians from this run.

### 7.2 Why the rules win on synthetic data, and the clustering effect

The E2 classifiers fail on whole unseen phrasings. For example, 11 of 12 utterances of "show number 2 and
number 4 side by side" were classified as SELECT, and all 9 of "outfit ideas for the office under 1200 LE" as
FILTER_PRICE. Validation-to-test accuracy fell by 0.10–0.13 for E2 but only 0.03 for E1. The rules, templates
and lexicon share one author, so the rule baseline is favoured by construction (value accuracy 1.000). This
result therefore does not show that rules generalise better to real users. The human test set addresses that
question [PENDING]. DistilBERT narrows the intent gap (+0.08 over E2a) but does not close it.

### 7.3 Does context help? (E4, `results/e4/synthetic_v1/`)

| NLU | Turn success, stateless | Turn success, with state | Context turns, with state | Reference resolution | Dialogue success (errors propagate) |
|---|---|---|---|---|---|
| Gold NLU | 0.347 | 1.000 | 1.000 | 1.000 | 1.000 |
| E1 rules | 0.306 | 0.923 | 0.944 | 0.962 | 0.647 |
| E2a TF-IDF+LR / CRF | 0.278 | 0.843 | 0.865 | 0.923 | 0.393 |
| E2b TF-IDF+SVM / CRF | 0.283 | 0.869 | 0.897 | 0.934 | 0.473 |
| E3a DistilBERT (s0) | 0.306 | 0.881 | 0.880 | 0.913 | 0.497 |

There are 1,652 test turns, of which 1,079 (65%) are context turns and 951 contain an item reference. With
state, the turn-success gain over stateless execution is +0.62 for E1 (dialogue-bootstrap 95% CI 0.596–0.637),
+0.56 for E2a (0.544–0.584), +0.59 for E2b (0.566–0.605) and +0.57 for E3a (0.554–0.593). (Turns are sampled from the test split with
replacement across dialogues, so intent accuracy over dialogue turns, 0.858–0.949, differs from §7.1.)
With its own states carried forward, DistilBERT's turn success (0.798) falls below E2b's (0.823) although it
is higher with the gold history (0.881 vs 0.869): its errors compound more (one seed; not tested). By definition, a context turn is one whose stateless outcome differs from the
gold outcome, so stateless success on context turns is 0 for every model. The informative numbers are how many
context turns the state tracker recovers given imperfect NLU (87–94%) and how quickly errors compound across a
dialogue (whole-dialogue success 0.39–0.65 for 4–7-turn dialogues).

(All rows are from the third E4 run. The second run added E3a; the third fixed an executor bug found in the chat
demo, where a requested colour did not outrank the attributes being kept. Dialogues are identical across runs and
no reported number moved by more than 0.004.)
Clarification below is scored on gold-history turns.

**Clarification.** On validation dialogues, raising τ above 0 lowered utility (+1 correct action, −1 wrong
action, 0 clarification) for both E2 models. For example, at τ = 0.5 E2a's utility fell from 0.781 to 0.724
while clarifications rose from 3.9% to 11.3%. τ was therefore set to 0, and the policy only asks when a
reference cannot be resolved (about 1% of test turns). On test, 12–15% of E2 turns, and 6.6% of E1 turns,
still execute a wrong action. For DistilBERT, validation utility peaked at τ = 0.95 (0.623 vs 0.595 at
τ = 0), so τ = 0.95 was used. On test it lowered utility (0.709, against 0.768 at τ = 0; the latter computed
afterwards for description only): wrong actions fell from 11.3% to 8.7% of turns, but 11.7% of turns became
clarification questions. Under a 1:1 cost and with 150 validation dialogues, we find no evidence that a
confidence threshold helps.

### 7.4 Latency (RQ4)

Median single-utterance NLU latency on CPU (Stage 4 run): E1 0.34 ms, E2a 4.1 ms, E2b 14.2 ms (calibrated SVM
ensemble), E3a DistilBERT 15.6–16.6 ms. Training on CPU: E2 4–110 s, DistilBERT 9–19 min per seed. All
models are fast enough for interactive use on CPU; GPU latency was not measured. Dialogue management adds a catalogue scan over 480 items per turn (not separately
timed).

## 8. Error analysis

Automatic first-pass categories, which team members must confirm in the `manual_category` column before
publication (`results/baselines/synthetic_v1/errors/*.csv`, `results/e4/synthetic_v1/turns__*__test.csv`):

| Suggested category | E1 | E2a | E2b |
|---|---|---|---|
| spelling variation | 18 | 19 | 18 |
| intent confusion (unseen wording) | 7 | 21 | 21 |
| context failure | 0 | 18 | 15 |
| reference span error | 7 | 1 | 1 |
| speech-transcription style | 1 | 7 | 5 |

Misspelled utterances (n = 29) reach only 0.38–0.41 frame accuracy for E1 and E2, because neither uses fuzzy
lexical matching. For DistilBERT (`results/stage4/synthetic_v1/errors/`), spelling variation remains the
largest category (14–17 errors per seed), followed by context failures (8–15), incorrect slot extraction
(9–13, against 1 for E2), unseen-wording intent confusion (9–21), reference span errors (7–8) and
speech-transcription style (5–9).

## 9. Limitations

1. All reported numbers are on synthetic, AI-drafted data. Real-user performance is unknown until the human test
   set is evaluated.
2. The rules, lexicon and templates share authorship, which favours E1.
3. The test set is small (254 utterances, 42 templates), and some labels are thin (PRICE_RELATIVE has 3 test spans).
4. Dialogues are simulated: the transition weights are hand-written, the utterances were written as single
   turns, and the catalogue is synthetic.
5. The ASR-style variation is simulated text. The demo's speech recogniser was only checked on two synthetic
   text-to-speech clips; recognition errors (WER) on real speech, and their effect on NLU, are not measured.
6. The system is English only, although the deployment context is Egypt.
7. Clarification is evaluated with a fixed cost of 1 for a wrong action. Other costs could change τ.
8. Transformers were trained on CPU only. BERT-base (E3b) was not run, the DistilBERT learning rate is at the
   edge of the grid, and one seed was used for tuning.
9. The synthetic test set was evaluated twice (Stage 3, Stage 4); no model was changed using Stage 4 test results.
10. The voice, hologram and photo try-on layers are demonstrated, not evaluated. Try-on uses drawn garments and a
    substitute mask; full-length garments gave inconsistent results across seeds in our checks.

## 10. Ethics and privacy

The NLU components process text only. Camera and microphone use, which belongs to the integration layers, requires
explicit consent in the interface and is refused by the server without it; audio and photos are processed in
memory on the local machine and are not sent to external services. Personal images and audio are not stored, and trained models never use personal images. Try-on
output is labelled as a preview that does not guarantee fit (the API attaches this notice to every try-on
action). No sensitive attributes are inferred from appearance or voice. A text interface is provided as a manual
alternative to voice, and the API offers an undo endpoint so users can correct misunderstood commands. Dialogue
sessions are held in memory only.

## 11. Conclusion

*On synthetic data only:* (RQ1) intent accuracy on unseen templates ranges from 0.79 (TF-IDF + LR) to 0.95
(rules); (RQ2) a jointly fine-tuned DistilBERT improves intent accuracy over TF-IDF + LR but is worse than a
lexicon-featured CRF on slots and not better on full frames; (RQ3) dialogue state is necessary for about two
thirds of simulated turns, and with it 87–94% of context turns succeed, but errors compound over a dialogue;
(RQ4) all models run in ≤ 17 ms per utterance on CPU, and a confidence-based clarification threshold did not pay
off. The rule baseline's lead is partly an artefact of shared authorship. The decisive next step is the
human-written test set; BERT-base on a GPU is the second. [PENDING: conclusions on human data.]

## References

Entries were checked against the source pages listed in `documentation/00_audit_and_research_plan.md` §13.
BERT and DistilBERT arXiv IDs were confirmed on their Hugging Face model cards on 2026-12-08; IDM-VTON and
CatVTON titles, authors and venues on their arXiv abstract pages on 2026-12-09; Whisper and SegFormer titles,
authors and arXiv IDs on their Hugging Face paper pages on 2026-12-09 (venues not checked, so not given).

- Q. Chen, Z. Zhuo, W. Wang, "BERT for Joint Intent Classification and Slot Filling," arXiv:1902.10909, 2019.
- J. Devlin, M.-W. Chang, K. Lee, K. Toutanova, "BERT: Pre-training of Deep Bidirectional Transformers for
  Language Understanding," NAACL-HLT 2019; arXiv:1810.04805.
- V. Sanh, L. Debut, J. Chaumond, T. Wolf, "DistilBERT, a distilled version of BERT: smaller, faster, cheaper and
  lighter," arXiv:1910.01108, 2019.
- S. Kottur, S. Moon, A. Geramifard, B. Damavandi, "SIMMC 2.0: A Task-oriented Dialog Dataset for Immersive
  Multimodal Conversations," EMNLP 2021, pp. 4903–4912.
- A. Saha, M. Khapra, K. Sankaranarayanan, "Towards Building Large Scale Multimodal Domain-Aware Conversation
  Systems," AAAI 2018.
- H. Wu, Y. Gao, X. Guo, Z. Al-Halah, S. Rennie, K. Grauman, R. Feris, "Fashion IQ: A New Dataset Towards
  Retrieving Images by Natural Language Feedback," CVPR 2021, pp. 11307–11317.
- H. Weld, X. Huang, S. Long, J. Poon, S. C. Han, "A survey of joint intent detection and slot-filling models in
  natural language understanding," arXiv:2101.08091, 2021.
- S. Larson, K. Leach, "A Survey of Intent Classification and Slot-Filling Datasets for Task-Oriented Dialog,"
  arXiv:2207.13211, 2022.
- Y. Choi, S. Kwak, K. Lee, H. Choi, J. Shin, "Improving Diffusion Models for Authentic Virtual Try-on in the
  Wild" (IDM-VTON), ECCV 2024; arXiv:2403.05139.
- Z. Chong, X. Dong, H. Li, S. Zhang, W. Zhang, X. Zhang, H. Zhao, D. Jiang, X. Liang, "CatVTON: Concatenation
  Is All You Need for Virtual Try-On with Diffusion Models," ICLR 2025; arXiv:2407.15886.
- A. Radford, J. W. Kim, T. Xu, G. Brockman, C. McLeavey, I. Sutskever, "Robust Speech Recognition via
  Large-Scale Weak Supervision" (Whisper), arXiv:2212.04356, 2022.
- E. Xie, W. Wang, Z. Yu, A. Anandkumar, J. M. Alvarez, P. Luo, "SegFormer: Simple and Efficient Design for
  Semantic Segmentation with Transformers," arXiv:2105.15203, 2021.
