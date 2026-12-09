# Human Test-Set Collection Protocol

**Why this matters.** The training corpus (`synthetic_v1`) is generated from templates drafted by an AI assistant.
A model evaluated only on held-out templates is evaluated on the same writing style it was trained on, so the
scores are likely optimistic. The **human-written test set is the primary benchmark of the paper**: it measures
whether the models generalise to how real people phrase requests. It must be written by team members (or
consenting volunteers). It cannot be generated.

## Order of work (important for independence)
1. **Write first, look later.** Writers must **not** open `data/raw/templates/`, `data/processed/`, `data/splits/` or
   `data/examples/` before finishing step 2. Reading the templates first would copy their style into the test set
   and defeat its purpose.
2. **Writing (≈1–1.5 h per person).** Each writer takes `data/raw/human/scenarios.csv` (35 situation cards) and
   writes **2 different utterances per card** in a copy of `collection_sheet_template.csv` named
   `collected_<writer>.csv`, giving ~70 utterances per person.
   - Write what you would actually *say or type* to a smart mirror. Short and long, polite and blunt are all fine.
   - Do not use the card's exact words. The card describes a situation, not a sentence.
   - Natural typos and lower-case are fine; do not add them on purpose.
   - English only for this version (Arabic / code-switching is future work).
3. **Only after writing**, writers may review the templates (`data/raw/templates/*.yaml`). Note unnatural templates
   in an issue list; edits are made in a new corpus version, never in-place (template files are append-only).
4. **Annotation.** Merge all collected rows into `annotation_<annotator>.csv` (format:
   `annotation_sheet_template.csv`). Give each row an id `hum-<writer>-<scenario>-<n>`. Fill `intent` and
   `annotated` (the text with inline markup) following `documentation/annotation_guidelines.md`. **The annotator
   must not be the writer of the row** when possible.
5. **Import and validate.**
   ```powershell
   .venv\Scripts\python -m fashion_nlu.data.import_markup data\raw\human\annotation_A2.csv data\raw\human\human_A2.jsonl
   .venv\Scripts\python -m fashion_nlu.data.validate data\raw\human\human_A2.jsonl
   ```
6. **Inter-annotator agreement.** A second annotator independently annotates a seeded random 40% subset (at least
   100 rows). The script blanks the annotation columns so the second annotator works blind. Do not discuss rows
   before both finish. Then:
   ```powershell
   .venv\Scripts\python scripts\sample_iaa_subset.py data\raw\human\annotation_A1.csv --fraction 0.4 --seed 13 --out data\raw\human\annotation_A2_iaa.csv
   ```
   After both annotators are done, import both sheets and compare them:
   ```powershell
   .venv\Scripts\python -m fashion_nlu.data.agreement data\raw\human\human_A1.jsonl data\raw\human\human_A2.jsonl --out results\iaa\round1
   ```
   Adjudicate every row in `results/iaa/round1/disagreements.csv` (fill the `resolution` column). Update the
   guidelines if a rule was unclear, and record the change in their change log.
7. The adjudicated file becomes `data/splits/human_test_v1/test.jsonl`. **It is frozen before any model is evaluated on it.**
   ```powershell
   .venv\Scripts\python scripts\freeze_human_test.py data\raw\human\annotation_final.csv
   ```
   The script imports and validates the sheet(s), refuses on any error, and writes `test.jsonl` plus `FROZEN.json`
   (SHA-256, counts, date). It never overwrites a frozen set; a correction becomes `human_test_v2`. Use
   `--source user_study` for volunteer data.
8. **Evaluate every model once** (no tuning on the human set; hyper-parameters are Stage 4's):
   ```powershell
   .venv\Scripts\python experiments\run_human_eval.py configs\experiments\human_eval.yaml
   .venv\Scripts\python experiments\analyze_run.py results\human\human_test_v1 data\splits\human_test_v1\test.jsonl human_test
   .venv\Scripts\python experiments\run_e4.py configs\experiments\e4_context_human.yaml
   ```
   `run_human_eval.py` refuses to run if the file's hash no longer matches `FROZEN.json`. Intervals are clustered
   by scenario card. The run is logged in `results/human/human_test_v1/RUN_LOG.md`.

## Markup quick reference
```
Try the [second](ITEM_POSITION) one
show me [black](COLOR) [jeans](CATEGORY) under [800 pounds](PRICE_MAX)
what goes with [these](ITEM_REFERENCE=current) [jeans](CATEGORY@base)?
[these](ITEM_REFERENCE=all) are [way too expensive](PRICE_RELATIVE=lower)
```
Values are inferred from the lexicon when omitted; give `=value` only when the validator reports `LEXICON_GAP`
or when context changes the meaning.

## Consent and privacy (volunteers outside the team)
- Collect text only: no names, no audio, no photos. The `writer` column holds a code (V01, V02, ...).
- Tell volunteers the purpose (a university NLP research project), that their sentences will be published in the
  dataset, and that they can withdraw before the dataset is frozen. Record consent (a ticked form) outside the repository.
- Set `meta.source = user_study` for volunteer data (`--source user_study`) and `team_written` for team members.

## Targets for 17 December
| Item | Minimum | Good |
|---|---|---|
| Writers | 2 | 4 (+ volunteers) |
| Human test utterances | 140 | 280+ |
| Double-annotated subset | 100 | 40% of all |
| Human multi-turn dialogues (stage 5) | 15 | 30 |
