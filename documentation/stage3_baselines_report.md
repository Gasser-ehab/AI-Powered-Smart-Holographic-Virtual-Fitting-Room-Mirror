# Stage 3 — Baseline results (E1 rules, E2 classical models)

Status: **complete on the synthetic test set only.** The team-written human test set (the primary
benchmark, see `data_collection_protocol.md`) does not exist yet. Every number below comes from
`results/baselines/synthetic_v1/` and was produced by
`experiments/run_baselines.py configs/experiments/baselines.yaml` (run on 2026-12-08), then
`experiments/analyze_baselines.py` and `experiments/plot_baselines.py` on the saved predictions.

## 1. What was compared

| ID | Intent model | Slot model | Tuned on validation |
|---|---|---|---|
| E1 | Ordered keyword/regex rules (`models/rules.py`) | Longest-match ontology gazetteer + price/ordinal/size patterns (`models/lexicon_matcher.py`) | Rules refined by hand over 3 rounds of **train/validation** errors |
| E2a | TF-IDF (word 1–2 + char_wb 2–5) + Logistic Regression | Linear-chain CRF (sklearn-crfsuite) with lexical, shape, ±2 window and lexicon-match features | C ∈ {0.1 … 100} by macro-F1 → **C = 100**; CRF c1/c2 grid by entity F1 → **c1 = 0.5, c2 = 0.1** |
| E2b | Same features + linear SVM, sigmoid-calibrated (5-fold) | Same CRF (trained once, shared) | **C = 10** |

All models share the tokenizer, the value normaliser (`attach_values`) and the rule "SMALL_TALK_HELP ⇒ no
slots". Data: `synthetic_v1` split, train 1,116 / validation 250 / test 254 utterances (test = 42
templates never seen in training, intent-stratified, grouped by template). Seed 20261208. CPU only.

**Test-set protocol.** The test split was not inspected during development. It was evaluated once
(`RUN_LOG.md`). The template-level statistics in §3 were computed afterwards from the saved predictions,
without refitting or re-running any model.

## 2. Results on `synthetic_test` (n = 254)

| Model | Intent acc. | Intent macro-F1 | Slot P / R / F1 | Value acc.¹ | Frame acc. | ECE | Latency median / p95 (ms)² |
|---|---|---|---|---|---|---|---|
| E1 rules | **0.949** | **0.946** | 0.995 / 0.944 / 0.969 | 1.000 | **0.870** | n/a³ | 0.34 / 0.53 |
| E2a TF-IDF+LR + CRF | 0.791 | 0.778 | 0.993 / 0.962 / **0.977** | 0.979 | 0.744 | 0.057 | 4.70 / 5.42 |
| E2b TF-IDF+SVM + CRF | 0.819 | 0.816 | 0.993 / 0.962 / **0.977** | 0.979 | 0.768 | 0.123 | 15.25 / 16.87 |

¹ canonical-value accuracy on exactly matched spans. ² batch size 1, one CPU process, includes slot
tagging. ³ the rule model produces no probabilities, so it cannot drive a confidence-based clarification
policy.

Validation scores for comparison (intent acc. / macro-F1 / slot F1): E1 0.980 / 0.980 / 0.989;
E2a 0.924 / 0.916 / 0.988; E2b 0.920 / 0.911 / 0.988. E1 was tuned by hand against these same errors, so
its validation score is optimistic by construction.

Figures: `results/baselines/synthetic_v1/figures/model_comparison__synthetic_test.png` and
`confusion_matrices__synthetic_test.png`.

## 3. How certain are these differences?

The split is grouped by template, and errors cluster by template. For example, E2b misclassifies 11 of
the 12 test utterances from one COMPARE template ("show number 2 and number 4 side by side" → SELECT)
and all 9 from one RECOMMEND template ("outfit ideas for the office under 1200 LE" → FILTER_PRICE).
The independent unit is therefore closer to the **42 templates** than to the 254 utterances, so the
utterance-level bootstrap CIs and McNemar p-values in `results.json` / `significance.json` overstate
certainty. We report the template-level (cluster) bootstrap as the primary uncertainty estimate
(`template_cluster_stats__synthetic_test.json`, 2,000 resamples).

| Model | Intent acc. 95% CI | Macro-F1 95% CI | Slot F1 95% CI | Frame acc. 95% CI |
|---|---|---|---|---|
| E1 | 0.889–0.987 | 0.806–0.983 | 0.941–0.987 | 0.776–0.938 |
| E2a | 0.662–0.905 | 0.596–0.883 | 0.961–0.990 | 0.620–0.859 |
| E2b | 0.695–0.924 | 0.649–0.915 | 0.961–0.990 | 0.648–0.875 |

Paired template-level differences (same resampled templates for both models):

| Comparison | Intent acc. Δ [95% CI] | Slot F1 Δ | Frame acc. Δ |
|---|---|---|---|
| E1 − E2a | **+0.157 [0.051, 0.278]** | −0.008 [−0.037, 0.009] | +0.126 [−0.024, 0.263] |
| E1 − E2b | **+0.130 [0.029, 0.246]** | −0.008 [−0.037, 0.009] | +0.102 [−0.040, 0.239] |
| E2a − E2b | −0.028 [−0.067, 0.007] | 0 (same CRF) | −0.024 [−0.059, 0.010] |

What the evidence supports:
* On this synthetic test set, the rule baseline classifies intents more accurately than both TF-IDF
  classifiers (CI excludes 0).
* Slot F1 of the rule gazetteer and the CRF cannot be distinguished (CI includes 0).
* Frame accuracy differences and LR vs SVM cannot be distinguished at the template level. The
  utterance-level McNemar test calls E1 vs E2 significant for frame accuracy (p < 0.001). We do not
  rely on it, because it ignores within-template correlation.

## 4. Why the rules win here, and why this is **not** a general conclusion

1. **Shared authorship.** The templates, the ontology lexicon and the rules were all drafted by the same
   AI assistant from the same annotation guidelines. The gazetteer covers the synthetic vocabulary
   almost by construction (E1 value accuracy 1.000). Real user language will contain words and
   constructions that no one wrote down. The human test set exists to measure exactly that.
2. **Small, template-poor training data.** 1,116 training utterances come from about 190 templates. The
   statistical models must generalize to unseen phrasings from roughly 25 phrasings per intent, and they
   fail on whole templates at a time (§3). Validation → test dropped by 0.10–0.13 accuracy for E2 but
   only 0.03 for E1. The validation templates happened to be closer to the training ones.
3. **Expected direction for Stage 4.** Pretrained transformers (E3) should generalize better to unseen
   phrasings. That is hypothesis H1 in the plan, still untested.

## 5. Error analysis (suggested categories, to be confirmed manually)

`errors/<model>__synthetic_test.csv` lists every utterance with a wrong intent, span or value. Each row
has an automatic `suggested_category` and an empty `manual_category` column. **A team member must fill in
`manual_category`** before the categories are reported in the paper.

| Suggested category | E1 | E2a | E2b |
|---|---|---|---|
| spelling_variation | 18 | 19 | 18 |
| intent_confusion_unseen_wording | 7 | 21 | 21 |
| context_failure (gold requires context, intent wrong) | 0 | 18 | 15 |
| reference_span_error | 7 | 1 | 1 |
| speech_transcription_style | 1 | 7 | 5 |
| value_normalisation_error | 0 | 7 | 7 |
| incorrect_slot_extraction | 0 | 1 | 1 |
| **total rows** | 33 | 74 | 68 |

Slices worth noting (from `results.json`):
* **Misspellings** (n = 29): frame accuracy only 0.38–0.41 for every model. The gazetteer has no fuzzy
  matching (by design), and the CRF relies on lexicon features.
* **Requests without context** (n = 68: SEARCH, RECOMMEND, SMALL_TALK): E2 intent accuracy 0.60–0.63,
  E1 0.88. The fresh-request intents have the most varied wording.
* Dominant E2 confusions: COMPARE→SELECT (13, "show X and Y side by side"), RECOMMEND→FILTER_PRICE /
  SEARCH ("outfit ideas … under 1500 LE", "what can I wear to …"), SEARCH↔FILTER_PRICE.
* Dominant E1 confusions: SEARCH→FILTER_PRICE (6, price stated with a misspelled category, so the
  "price + category ⇒ SEARCH" rule cannot fire).

## 6. Known issues found in this run (not fixed, to keep the reported run reproducible)

1. **"these/those" values in E2.** The rule matcher sets `these` → `current` before a pair noun ("these
   jeans"), but the shared value normaliser does not. So E2's CRF spans for "these boots" get value
   `None`, which causes all 7 E2 value errors. Fix planned at the start of Stage 4: move the rule into the
   shared normaliser, then re-run *all* models together. That will be the second test evaluation, and
   it will be logged in `RUN_LOG.md`. The fix was found via test errors, so post-fix E2 value accuracy is
   not an unbiased estimate.
2. **LR picked C at the upper edge of its grid (100)**, also after the grid was widened from 30 on
   validation evidence. The grid will not be widened again based on these test results.
3. **LinearSVC convergence warning** in one calibration fold (liblinear default `max_iter=1000`).
4. `results.json` of this run has utterance-level CIs only. The runner has since gained template-level
   CIs (`ci95_template_cluster`) for future runs. For this run they live in
   `template_cluster_stats__synthetic_test.json`.
5. Latency is measured on the development laptop. The hardware is recorded in `results.json` →
   `environment`.

## 7. Limitations

* Synthetic test only: these numbers say nothing yet about real users. No human test set, no inter-
  annotator agreement, no speech input (the `asr_style` tag is simulated text, not ASR output).
* Small test set (254 utterances, 42 templates). Thin labels: PRICE_RELATIVE has 3 test spans, and
  PATTERN, MATERIAL, SEASON and PREFERENCE have 6 each. Per-label F1 for these is not meaningful.
* Single-turn evaluation: context is not used by any Stage 3 model. Context-dependent utterances are
  judged only on their surface form (E4 addresses this).
