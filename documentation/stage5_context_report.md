# Stage 5: Dialogue context (E4) and the dialogue manager

Status: **E4 complete for E1, E2 and E3a (DistilBERT) on simulated dialogues built from synthetic data.** The
tables below are from the third E4 run (2026-12-09). The second run added E3a and used the catalogue file
regenerated with LF line endings (same items, new SHA-256) and the revised outfit-recommendation colour rule (a
coloured base garment now gets neutral companions). The third run fixes an executor bug found while testing the
chat demo: a requested attribute did not outrank the kept ones, so "in white" on a black slim linen shirt
returned the same black shirt. Dialogues and utterances are identical across runs; the fix changed the gold
outcome of 61 of 1,652 test turns, and every reported number moved by at most 0.004 (E3a's selected τ, chained
success and reference resolution did not change). Every number below comes from `results/e4/synthetic_v1/`,
produced by `experiments/run_e4.py configs/experiments/e4_context.yaml` (`RUN_LOG.md` records all three runs and
a first attempt that crashed).

## 1. Question

RQ3: *Does dialogue context improve the resolution of follow-up requests?* We answer it with end-to-end task
success. A turn counts as a success only if the system executes exactly the action the gold annotation implies
(same action kind, same item IDs, same extras such as size), measured on simulated dialogues.

## 2. Components (`src/fashion_nlu/dialogue/`)

| File | What it does |
|---|---|
| `catalog.py` | Synthetic catalogue: 480 items (4 models × 5 colours for each category), seeded prices in EGP, material/style/pattern/season/occasion tags. Saved to `data/catalog/catalog_v1.json`. **Not real products.** |
| `manager.py` | `DialogueState` (shown results, active item, try-on history, last comparison, last search constraints, requested size); reference resolver (ordinal positions, "it/this/that one", "the other one", "the previous one", "them/these", base-garment categories); deterministic executor (search with hard filters on category/price/exclusions and soft ranking on other attributes; price filter relative to the active item or shown results; colour/pattern/material/size variants; compare; complementary-category outfits). |
| `simulator.py` | Seeded random walk over next intents with hand-written transition weights. At each step it samples a real annotated utterance of that intent from the chosen split. The utterance is accepted only if its gold frame executes in the current gold state (≥ 2 results for searches, a resolvable reference, the named category matching the referent). No utterance repeats within a dialogue. |
| `evaluation/dialogue_eval.py` | Per-turn scoring, clarification utility, τ tuning, dialogue-level bootstrap. |

**Context turn.** A turn whose executed outcome *without* state (an empty state) differs from its gold outcome.
By this definition, stateless success on context turns is always 0. It is a property of the turn, not a model result.

## 3. Conditions compared

1. **Stateless.** Each turn is executed on an empty state: the system has no memory.
2. **Stateful (oracle history).** Each turn is executed on the *gold* state before it, using the model's NLU.
   This isolates the error of one turn.
3. **Chained.** The model's own predicted states propagate. A wrong action changes what the user is "looking at",
   so later references can go wrong too. This is the realistic setting.
4. **Clarify@τ.** Scored on the stateful (oracle-history) turns: the system asks instead of acting when a
   reference cannot be resolved or when intent confidence < τ. (Chained success in condition 3 does not use
   the threshold.) Utility is +1 for a correct action, −1 for a wrong action and 0 for a
   clarification. τ ∈ {0, 0.05, …, 1} was tuned on **validation** dialogues only.

Data: 150 validation dialogues (798 turns, seed 1) from the validation split and 300 test dialogues (1,652 turns,
seed 2) from the test split; 4–7 turns each. A **GOLD_NLU** row (gold intent and spans) checks the executor and
simulator: it must reach 1.0, and it does.

## 4. Results (test dialogues; 95% CIs from 2,000 dialogue-level bootstrap resamples)

| NLU | Intent acc. (turns) | Stateless | Stateful | Context turns, stateful | Non-context turns, stateful | Reference resolution (n = 951) | Chained turn success | Dialogue success (chained) |
|---|---|---|---|---|---|---|---|---|
| GOLD_NLU | 1.000 | 0.347 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| E1 rules | 0.949 | 0.306 | 0.923 [0.910, 0.936] | 0.944 | 0.883 | 0.962 | 0.890 [0.867, 0.910] | 0.647 |
| E2a TF-IDF+LR / CRF | 0.858 | 0.278 | 0.843 [0.825, 0.859] | 0.865 | 0.803 | 0.923 | 0.774 [0.744, 0.802] | 0.393 |
| E2b TF-IDF+SVM / CRF | 0.884 | 0.283 | 0.869 [0.852, 0.885] | 0.897 | 0.817 | 0.934 | 0.823 [0.795, 0.849] | 0.473 |
| E3a DistilBERT (s0) | 0.896 | 0.306 | 0.881 [0.865, 0.896] | 0.880 | 0.883 | 0.913 | 0.798 [0.766, 0.829] | 0.497 |

E3a's chained turn success (0.798) is below E2b's (0.823) although its oracle-history success is higher
(0.881 vs 0.869): its errors propagate more (one seed; the difference between the two was not tested).

There are 1,079 context turns (65.3% of turns). Paired gain of stateful over stateless: E1 +0.617 [0.596, 0.637],
E2a +0.565 [0.544, 0.584], E2b +0.586 [0.566, 0.605], E3a +0.574 [0.554, 0.593].

### Clarification policy

Validation utility by τ (selected values; full curve in `results.json`, `validation_tau_curve`):

| τ | E2a utility | E2a clarify rate | E2a wrong-action rate | E2b utility | E2b clarify rate | E2b wrong-action rate |
|---|---|---|---|---|---|---|
| 0.0–0.3 | **0.781** | 0.039 | 0.090 | **0.752** | 0.033 | 0.108 |
| 0.4 | 0.761 | 0.059 | 0.090 | 0.749 | 0.065 | 0.093 |
| 0.5 | 0.724 | 0.113 | 0.081 | 0.736 | 0.134 | 0.065 |
| 0.7 | 0.688 | 0.224 | 0.044 | 0.445 | 0.508 | 0.024 |
| 0.9 | 0.439 | 0.516 | 0.023 | 0.130 | 0.860 | 0.005 |

The best τ is the lowest value in the grid (ties are broken towards the smallest τ), so τ = 0 for both. A
confidence threshold catches some wrong actions, but it costs more correct actions than it saves under this
utility. E1 has no confidence, so its policy only asks on unresolved references. On test with τ = 0: E1 success
0.923 / wrong 0.066 / clarify 0.011 (utility 0.857); E2a 0.843 / 0.146 / 0.010 (0.697); E2b 0.869 / 0.121 /
0.010 (0.748). E3a (τ = 0.95, selected on validation where utility was 0.623 against 0.595 at τ = 0): success
0.796 / wrong 0.087 / clarify 0.117 (utility 0.709). At τ = 0 its test utility would have been 0.768 (computed
afterwards, descriptive only), so the threshold chosen on validation did not transfer.

## 5. What this does and does not show

- **Context matters for this task.** Two thirds of the simulated turns cannot be executed without dialogue state.
  Given state, the four NLU models recover 87–94% of those turns, and references resolve 91–96% of the time.
  The gain is large and its CI is far from 0. Part of the gain is true by definition (stateless context turns
  score 0), so the informative numbers are the stateful and chained rates, not the size of the gain.
- **Error compounding is the main problem.** Turn success with chained states is 3–8 points below oracle-history
  success, and only 39–65% of 4–7-turn dialogues finish without a single wrong action. One NLU error early
  in a dialogue changes what later references point to.
- **The confidence-based clarification policy did not help** on validation for the E2 models. This is a negative
  result under one cost setting (a wrong action costs 1). With a higher cost for wrong actions (e.g. a try-on
  render that takes seconds), a positive τ could win. Whether calibrated transformer probabilities change this is
  no: for DistilBERT the validation-selected threshold lowered test utility (0.709 vs 0.768).
- **E1 > E2 here repeats the Stage 3 result**, and the same caveat applies: the rules share an author with the
  templates. It is not evidence about real users.

## 6. Limitations

1. The dialogues are simulated. The transition weights are hand-written, and the utterances were written as stand-alone
   turns, so real follow-ups (ellipsis such as "and in blue?", corrections, topic switches) are under-represented.
2. Rejection sampling keeps only turns whose gold frame executes. Requests that are impossible in the current
   state, which real users would make, are not tested.
3. The catalogue is synthetic (480 items) and the executor is deterministic. Search ranking quality is not evaluated.
4. Exchange rates for USD/EUR prices are fixed placeholders (50 and 55 EGP), not real rates.
5. Clarification is scored with one utility function. The τ grid has a step of 0.05.
6. Results are on synthetic data only. The human dialogues described in the collection protocol have not been collected.

## 7. Reproduce

```powershell
.venv\Scripts\python experiments\run_e4.py configs\experiments\e4_context.yaml
```

The catalogue, dialogues and model fits are seeded. `results.json` records the SHA-256 of the data files and the
catalogue, and the software environment.
