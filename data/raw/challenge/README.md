# Challenge set v1 (secondary test, not human data)

162 unique English requests, all outside the project's own templates.

**Where they come from**
- 150 from a typed document the team supplied ("100 Multi-Slot Fashion Assistant Examples (NLU Training Set)",
  numbered 1-150). Its own text says the sentences are "written the way real people type" and made casual "to mimic
  real input". They are therefore synthetic. Who or what wrote them has not been confirmed.
- 12 search requests that appear only on two handwritten pages (p4, p7) the team supplied. Writer not confirmed.
- The other 18 handwritten sentences repeat items 65-82 of the document, so they are not counted twice
  (column `notebook_page` marks them).

**How it may be described.** As an externally supplied synthetic challenge set. Never as user data or a human-written
test set (`source = external_synthetic`). It does not replace `human_test_v1`.

**Labels.** Intents are exactly as supplied. Slot labels were mapped to `documentation/annotation_guidelines.md` by an AI
assistant before any model was run on the set, and have had no human review yet. Rules used:
- spans are minimal, and only words that are in the text are marked;
- garment, colour, fabric, style, pattern and occasion words that the ontology does not know are still marked, with no value;
- supplied PREFERENCE labels such as "comfy" or "waterproof" are dropped (PREFERENCE is only like/dislike), as are ages;
- ATTRIBUTE_TARGET is marked only when the attribute is named; described items ("the red coat") are COLOR/CATEGORY;
- 8 requests that fit more than one intent keep the supplied intent and have `ambiguous = yes`.

Frozen copy: `data/splits/challenge_v1/` (do not edit; make a v2 instead).
