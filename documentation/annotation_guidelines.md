# Annotation Guidelines — Fashion NLU Corpus

**Version 0.1.1** (matches `configs/ontology.yaml` version). Draft. To be revised after the first
inter-annotator agreement (IAA) round. Every change is recorded in the change log (§9).

## 1. Purpose and unit of annotation
We annotate **one user utterance at a time** with:
1. exactly one **intent** (§3),
2. zero or more **slot spans** with canonical values (§4),
3. **context information**: whether the utterance can only be interpreted using earlier turns (§5),
4. optionally, the **expected action** frame (§6),
5. **provenance metadata** (§7).

The record format is defined in `src/fashion_nlu/schema/records.py` (JSON Schema:
`data/schema/utterance_record.schema.json`). Worked examples are in `data/examples/schema_examples.jsonl`.
Always run the validator before submitting a file:

```
python -m fashion_nlu.data.validate your_file.jsonl
```

## 2. General principles
- Annotate what the user **said**, not what the system should have shown.
- Judge the utterance as it would be heard **at that point in the conversation** (for dialogue turns, read the earlier turns first).
- If two readings are equally plausible, choose the more frequent one, set `meta.ambiguous = true`, and explain in `meta.notes`.
- Do not "fix" the text. Typos and ASR-like errors remain in `text`; they are part of the data.
- Never annotate inferred personal attributes (gender, age, body type, ethnicity). There are no slots for them.

## 3. Intents

| Intent | Use when the user… | Typical cues |
|---|---|---|
| `SEARCH_CLOTHING` | asks to see garments described by attributes; starts a new result list | show me, find, I want, do you have, looking for |
| `TRY_ON_ITEM` | wants a garment rendered on their image | try, put it on me, see it on me, how would it look on me |
| `CHANGE_ATTRIBUTE` | wants the active/referenced garment in a different color/size/style, or expresses dislike of one of its attributes | in white, a size up, make it larger, I don't like this color |
| `FILTER_PRICE` | changes only the price constraint of the current results | cheaper, under 500, more expensive ones |
| `RECOMMEND_OUTFIT` | asks what matches a garment, or for a complete outfit | what goes with, pair it with, complete the look, outfit for a wedding |
| `COMPARE_ITEMS` | asks to compare two or more garments | compare, which is better, difference between |
| `SELECT_ITEM` | picks / opens a displayed garment without trying it on | the second one, open the first, that one, I'll take the third |
| `SMALL_TALK_HELP` | greets, thanks, asks for help, or requests something unsupported | hi, thanks, what can you do, book me a taxi |

### 3.1 Decision rules for confusable pairs
1. **TRY_ON_ITEM vs SELECT_ITEM.** If the user asks to *see the garment on themselves* → `TRY_ON_ITEM`. A bare
   position or choice ("the second one", "not that one, the first") → `SELECT_ITEM`.
2. **SEARCH_CLOTHING vs FILTER_PRICE.** If the utterance names a garment category or new non-price attributes
   → `SEARCH_CLOTHING` (price becomes a slot): "black shirts under 500 pounds". If it *only* changes price
   → `FILTER_PRICE`: "something cheaper", "under 1000 pounds".
3. **SEARCH_CLOTHING vs CHANGE_ATTRIBUTE.** If the user wants *the same garment* with a changed attribute
   ("do you have it in white?", "change it to white") → `CHANGE_ATTRIBUTE`. If they ask for a *different set*
   of garments ("show me white shirts instead") → `SEARCH_CLOTHING`.
4. **Size changes** ("make it larger", "a size up") → `CHANGE_ATTRIBUTE` with a `SIZE` slot. (The proposal's
   `CHANGE_SIZE` is merged into `CHANGE_ATTRIBUTE`.)
5. **RECOMMEND_OUTFIT vs SEARCH_CLOTHING.** "What goes with these jeans?" / "shoes to match this dress" →
   `RECOMMEND_OUTFIT`. A plain "show me shoes" → `SEARCH_CLOTHING`.
6. **Expressions of dislike** about the current item ("I hate this color") → `CHANGE_ATTRIBUTE`. A general
   preference stated while searching ("I don't like yellow, show me dresses") → `SEARCH_CLOTHING` with a
   `PREFERENCE` slot attached to the color.
7. **Multi-intent** ("show me black shirts and try the first one"): label the **first executable** intent,
   set `meta.multi_intent = true`. Multi-intent records are reported separately and excluded from the main test set.

## 4. Slots

### 4.1 Span boundaries (applies to all slots)
- Mark the **minimal** span that carries the meaning; exclude surrounding articles and prepositions
  ("a **black** **T-shirt**", "under **500 pounds**").
- Exceptions where the function words are part of the expression: `ITEM_REFERENCE` ("**the other one**",
  "**this one**") and multi-word lexicon entries ("**a size up**", "**dark blue**").
- Spans must start and end on token boundaries (the validator enforces this). Never include trailing punctuation.
- Spans never overlap. Attributes written together are separate spans: "**slim**-**fit**" is one token, so it is one `STYLE` span.

### 4.2 Slot inventory
| Slot | Span | Value |
|---|---|---|
| `CATEGORY` | garment noun, incl. plurals: "jeans", "T-shirts" | canonical category (`t-shirt`) |
| `COLOR` | color word(s): "dark blue", "darker" | canonical color or `darker`/`lighter` |
| `STYLE` | fit/cut/style: "oversized", "long-sleeve", "formal" | canonical style |
| `SIZE` | "XL", "medium", "size 42", "a size up" | `XS`…`XXL`, numeric string, or `larger`/`smaller` |
| `MATERIAL` | "cotton", "leather" | canonical material |
| `PATTERN` | "striped", "floral" | canonical pattern |
| `SEASON` | "winter", "fall" | canonical season |
| `OCCASION` | "wedding", "office", "gym" | canonical occasion |
| `PRICE_MAX` | number + currency only: "under **1000 pounds**", "max **$50**" | `{"amount": 1000, "currency": "EGP"}` |
| `PRICE_MIN` | "over **500**", "at least **300 LE**" | as above |
| `PRICE_RELATIVE` | "**cheaper**", "**more expensive**" | `lower` / `higher` |
| `ITEM_POSITION` | ordinal only: "the **second** one", "**number 3**", "the **last** one" | int, 1-based; `-1` = last |
| `ITEM_REFERENCE` | deictic/anaphoric expression: "**it**", "**this one**", "**the other one**", "**these**" | `current` / `other` / `previous` / `all` |
| `ATTRIBUTE_TARGET` | the attribute noun: "this **color**", "compare the **prices**" | `color`, `size`, `style`, `fit`, `material`, `pattern`, `price`, `length` |
| `PREFERENCE` | evaluative verb phrase, no subject: "I **don't like**", "I **love**" | `like` / `dislike` |

### 4.3 Price rules
- "between 500 and 800" → `PRICE_MIN`=500, `PRICE_MAX`=800 (two spans; the currency word is included in the span it follows).
- "around 500" → `PRICE_MAX`, note "approximate" in `meta.notes` (approximation is a v0.2 candidate).
- Currency defaults to **EGP** when none is said. "pounds"/"LE"/"EGP" → EGP; "$"/"dollars" → USD.

### 4.4 Values
- Fill `value` with the canonical value from `configs/ontology.yaml`. The authoring helper and validator infer it
  from the lexicon; you only need to type it when the lexicon cannot (validator `LEXICON_GAP`) or when context
  overrides the default reading.
- If a word should be in the lexicon but is not, **do not invent a value**: add the synonym to the ontology in a
  separate, reviewed change and log it in §9.
- A value outside the ontology is an error (`INVALID_VALUE`). If a genuinely new canonical value is needed,
  raise it with the team; do not add it silently.

### 4.5 Roles (`CATEGORY` only)
In `RECOMMEND_OUTFIT` and `COMPARE_ITEMS`, mark `role: "base"` for the garment the user already has / is
wearing and `role: "target"` for the garment type they want suggested: "what **shoes**(target) go with these
**jeans**(base)?".

### 4.6 "these" / "those"
"these jeans" (a pluralia-tantum garment: jeans, trousers, shorts, sneakers) usually refers to the **active item**
→ `ITEM_REFERENCE` value `current`. A bare "these"/"those" referring to the result list → `all`. The lexicon does
not decide this; the annotator does.

## 5. Context
Set `context.requires_context = true` when the utterance cannot be executed without earlier turns, and list
every phenomenon present:

| Phenomenon | Example |
|---|---|
| `positional_reference` | "try the **second** one" |
| `deictic_reference` | "make **it** larger", "**these** jeans" |
| `anaphoric_other` | "show me **the other one**" |
| `attribute_reference` | "try the **red** one" (an item picked by description among the shown results) |
| `relative_price` | "something **cheaper**" |
| `relative_attribute` | "a size **up**", "**darker**" |
| `ellipsis` | "and in white?", "under 1000 pounds" |
| `preference_carryover` | after "I hate yellow": "show me dresses" (must still exclude yellow) |

## 6. Expected action (optional in v0.1; required for dialogue test data)
`expected_action.type` normally follows the intent (SEARCH_CLOTHING→SEARCH, FILTER_PRICE→FILTER,
TRY_ON_ITEM→TRY_ON, CHANGE_ATTRIBUTE→MODIFY, RECOMMEND_OUTFIT→RECOMMEND, COMPARE_ITEMS→COMPARE,
SELECT_ITEM→SELECT, SMALL_TALK_HELP→RESPOND). Use **CLARIFY** — with a `clarification_question` — when a
careful human assistant would have to ask before acting (e.g. "try that one" with five items shown and none active).

## 7. Provenance metadata (`meta`)
- `source`: `team_written`, `template_generated`, `llm_paraphrase`, `simmc2_reannotated`, `user_study`, or
  `schema_example`. **Generated text is never labelled as user data.** `user_study` only with documented consent.
- `author`: annotator code (A1, A2, …). No personal names in data files.
- `paraphrase_group`: same ID for utterances written as variants of one request or produced from one template.
  The splitter keeps a group inside a single split, to prevent train/test leakage.
- `variation_tags`: `short_command`, `polite`, `question`, `paraphrase`, `misspelling`, `price_expression`,
  `ambiguous`, `multi_intent`, `negation`, `colloquial`, `follow_up`, `asr_style` (lower-case, no punctuation, as a speech recogniser would output).
- `author` for template-generated data is the template file's author field: `LLM-draft` (drafted by an AI
  assistant, not yet reviewed) or e.g. `LLM-draft/A2-reviewed`.

## 8. Inter-annotator agreement procedure
1. Draw a stratified random subset (≥ 200 utterances, all intents, seed recorded) **before** looking at model results.
2. Annotators A1 and A2 label it independently, without discussing items, using these guidelines only.
3. Compute Cohen's κ (intents) and span-level F1 between annotators (slots: exact span + label; values separately).
4. Adjudicate every disagreement together; record each decision and, if it reveals an unclear rule, update this
   document (new version + change log).
5. Report κ, slot agreement F1, number of disagreements by type, and the adjudication outcome in the dataset card.

## 9. Change log
| Version | Date | Change |
|---|---|---|
| 0.1.1 | 2026-12-08 | Added context phenomenon `attribute_reference` and variation tag `asr_style`; "too expensive"/"too pricey" (lower) and "too cheap" (higher) added to the `PRICE_RELATIVE` lexicon. |
| 0.1.0 | 2026-12-08 | Initial schema: 8 intents, 15 slots, canonical lexicon, roles, context phenomena, action frames. `CHANGE_SIZE` merged into `CHANGE_ATTRIBUTE`; `SMALL_TALK / HELP` named `SMALL_TALK_HELP`; "these/those" removed from the automatic `ITEM_REFERENCE` lexicon. |
