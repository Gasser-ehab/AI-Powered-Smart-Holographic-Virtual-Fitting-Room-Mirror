# Stage 4: Joint transformer (E3) vs. the baselines

Status: **E3a (DistilBERT) complete on the synthetic test set; E3b (BERT-base) not run.** All numbers below come
from `results/stage4/synthetic_v1/`, produced on 2026-12-09 by:
1. `experiments/tune_transformers.py`, which chose the learning rate on validation.
2. `experiments/run_stage4.py`, which trained all models and ran one logged test evaluation.
3. `experiments/analyze_run.py` and `experiments/plot_stage4.py`, which work from saved predictions only.

The human-written test set still does not exist, so nothing here is evidence about real users.

## 1. Setup

- **Model.** DistilBERT-base-uncased (Apache-2.0), with an intent head on the first token and a BIO slot head on
  the first sub-token of each word. Loss = intent CE + slot CE. Training: AdamW, linear warm-up (10%) and decay,
  weight decay 0.01, dropout 0.1, batch 16, max 20 epochs, early stopping (patience 4) on
  mean(validation intent macro-F1, validation slot F1).
- **Hardware: CPU only** (torch 2.15.0+cpu, transformers 5.27.0, Intel CPU, 10 threads). A CUDA build could not be
  downloaded in time; the laptop's RTX 4060 also reported an unknown device state. One training run took 7–22 min.
- **E3b (BERT-base) was not run.** At about 2× DistilBERT's cost on CPU, its 3 tuning runs plus 5 seeds did not
  fit the deadline. It is disabled in `configs/experiments/transformers.yaml`, with the reason written there, and
  should be run on a GPU. RQ2 is therefore answered for DistilBERT only.
- **Learning rate** (seed 0, validation only; `tuning.json`):

  | lr | Best val. score | Best epoch |
  |---|---|---|
  | 2e-5 | 0.878 | 8 |
  | 5e-5 | 0.892 | 4 |
  | **1e-4** | **0.940** | 16 |

  1e-4 is the upper edge of the grid, so a higher rate might score higher; the grid was not widened (time).
  At 1e-4 the validation score is flat from epoch 9 (0.935–0.940), so the 20-epoch limit is not binding
  (`figures/training_curves.png`).
- **Seeds 0–4** at lr 1e-4. Seed 0 had the best validation score (0.940) and is saved for the API and E4
  (`artifacts/nlu/E3a_distilbert`, not committed).
- **Test protocol.** This was the **second** evaluation of the synthetic test set. The first was Stage 3. The
  baselines were re-run in the same job, with the shared "these/those" value fix found through Stage 3's test
  errors. Their intent and slot scores are unchanged from Stage 3, and their value accuracy went from 0.979 to
  1.000.

## 2. Results on `synthetic_test` (n = 254 utterances, 42 unseen templates)

| Model | Intent acc. | Macro-F1 | Slot F1 | Value acc. | Frame acc. | ECE | Latency median (ms, CPU) |
|---|---|---|---|---|---|---|---|
| E1 rules | **0.949** | **0.946** | 0.969 | 1.000 | **0.870** | – | 0.34 |
| E2a TF-IDF+LR / CRF | 0.791 | 0.778 | **0.977** | 1.000 | 0.744 | 0.057 | 4.1 |
| E2b TF-IDF+SVM / CRF | 0.819 | 0.816 | **0.977** | 1.000 | 0.768 | 0.123 | 14.2 |
| E3a DistilBERT, mean ± sd of 5 seeds | 0.872 ± 0.020 | 0.875 ± 0.021 | 0.911 ± 0.003 | 0.993–0.998 | 0.750 ± 0.026 | 0.100 | 15.6–16.6 |

Per seed (intent acc. / slot F1 / frame acc.): s0 0.870 / 0.912 / 0.744; s1 0.886 / 0.908 / 0.752;
s2 0.839 / 0.912 / 0.713; s3 0.874 / 0.915 / 0.760; s4 0.890 / 0.909 / 0.784.

**Template-level 95% CIs** (2,000 cluster-bootstrap resamples; transformers averaged over seeds,
`family_stats__synthetic_test.json`): E3a intent accuracy [0.767, 0.957], slot F1 [0.838, 0.969] and frame
accuracy [0.629, 0.865].

**Paired template-level differences** (mean [95% CI]):

| Comparison | Intent acc. | Slot F1 | Frame acc. |
|---|---|---|---|
| E1 − E3a | +0.077 [0.013, 0.155] | +0.058 [−0.009, 0.135] | +0.120 [−0.023, 0.255] |
| E3a − E2a | +0.080 [0.005, 0.170] | −0.066 [−0.134, −0.012] | +0.006 [−0.099, 0.116] |
| E3a − E2b | +0.053 [−0.016, 0.131] | −0.066 [−0.134, −0.012] | −0.017 [−0.129, 0.091] |

## 3. What the evidence supports

- **Intent.** DistilBERT generalises to unseen templates better than TF-IDF + LR (CI excludes 0). Against the SVM
  the difference is not distinguishable. The rule baseline remains better than DistilBERT on intent; the shared
  authorship of rules and templates still favours E1 (Stage 3 report, §5).
- **Slots.** DistilBERT is **worse** than the CRF (−0.066, CI excludes 0). The loss is concentrated in rare and
  lexicon-driven labels (seed 0, F1 on test vs. E2a's CRF): PRICE_RELATIVE 0.00 vs 0.80 (3 spans),
  PATTERN 0.25 vs 1.00 (6), PRICE_MIN 0.54 vs 0.94 (18; mostly missed, recall 0.39), ITEM_REFERENCE 0.80 vs
  0.98 (58). With 1,116 training utterances the transformer sees few examples of these, while the CRF has
  lexicon-match features. The automatic error categories agree: "incorrect slot extraction" accounts for 9–13
  errors per DistilBERT seed but only 1 for E2.
- **Frame accuracy** (intent and every span correct) shows no distinguishable difference between DistilBERT and
  either E2 model. The intent gain is cancelled by the slot loss.
- **RQ2 answer (synthetic data, DistilBERT only):** the transformer improves intent classification over TF-IDF + LR,
  does not improve slot extraction, and does not improve full-frame accuracy. It does not beat the rule
  baseline on this data. This must be re-tested on the human test set before any general claim.
- **Seed variation matters.** Intent accuracy ranges from 0.839 to 0.890 across seeds, wider than the gap between
  E3a and E2b. A single-seed comparison would have been misleading.
- **Calibration.** Mean ECE 0.100 (0.074–0.120), between E2a (0.057) and E2b (0.123).
- **Cost.** About 16 ms per utterance on CPU, against 0.3 ms (E1) and 4–14 ms (E2). Training: 9–19 min per seed on CPU,
  against 4–110 s for E2. GPU latency was not measured.

## 4. In dialogue (E4 re-run, `results/e4/synthetic_v1/`)

The saved seed (s0) was added to E4, which was re-run with the LF-normalised catalogue and the revised outfit rule,
and re-run once more after an executor fix found in the chat demo (a requested colour now outranks the kept
attributes; all numbers moved by at most 0.004; logged in `RUN_LOG.md`). Clarification is scored on gold-history turns;
chained success does not use it. On 300 test
dialogues (1,652 turns):

| NLU | Stateful turn success | Context turns | Reference resolution | Chained turn success | Dialogue success |
|---|---|---|---|---|---|
| E1 rules | 0.923 | 0.944 | 0.962 | 0.890 | 0.647 |
| E2b TF-IDF+SVM / CRF | 0.869 | 0.897 | 0.934 | 0.823 | 0.473 |
| E3a DistilBERT (s0) | 0.881 | 0.880 | 0.913 | 0.798 | 0.497 |

DistilBERT's turn-level success with the gold history is slightly above E2b's, but with its own states carried
forward ("chained") it falls below E2b (0.798 vs 0.823; one seed, difference not tested). Its errors compound
more across a dialogue, partly because it resolves fewer references (0.913 vs 0.934).

**Clarification threshold.** For DistilBERT, validation utility peaked at τ = 0.95 (0.623 against 0.595 at
τ = 0), so τ = 0.95 was selected. **On test this choice lowered utility**: 0.709 at τ = 0.95 against 0.768 at
τ = 0. The τ = 0 value was computed afterwards, for description only; τ was not re-selected. The policy cut
wrong actions from 11.3% to 8.7% of turns, but asked for clarification on 11.7% of turns and lost more correct
actions than it saved. Together with the E2 result (τ = 0 chosen), the evidence so far does not support a
confidence threshold for clarification under a 1:1 cost. The validation dialogues (150) are small, and the
validation utility at τ = 0 (0.595) is far below test (0.768), which suggests the validation estimate is noisy.

## 5. Limitations

1. CPU only. E3b (BERT-base) was not run, and GPU latency was not measured.
2. The learning rate sits at the grid edge. One tuning seed.
3. Second evaluation of the same synthetic test set (the first was Stage 3; no model or rule was changed using
   Stage 4 test results).
4. Synthetic test data, 42 templates. Per-label results for rare slots rest on 3–18 spans.
5. Error categories are automatic suggestions; the `manual_category` column still needs the team's review.

## 6. Reproduce

```powershell
.venv\Scripts\python experiments\tune_transformers.py configs\experiments\transformers.yaml
.venv\Scripts\python experiments\run_stage4.py configs\experiments\transformers.yaml
.venv\Scripts\python experiments\analyze_run.py results\stage4\synthetic_v1 data\splits\synthetic_v1\test.jsonl synthetic_test
.venv\Scripts\python experiments\plot_stage4.py results\stage4\synthetic_v1 synthetic_test
.venv\Scripts\python experiments\run_e4.py configs\experiments\e4_context.yaml
```
