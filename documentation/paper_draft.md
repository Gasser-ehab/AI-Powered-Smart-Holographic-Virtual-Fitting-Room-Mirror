# Context-Aware Conversational Understanding for a Virtual Fitting-Room Mirror

Authors: Gasser Ehab; Yassin Ahmed; Seif Ashraf; Abdullah Essam; Hana Ahmed; Salma Sameh
Affiliation: Faculty of Engineering, Suez Canal University, Ismailia, Egypt
Course: ICE 354 Natural Language Processing, supervised by Dr. Ahmed Magdy

<!-- Every number comes from a file under results/; each table names its folder here.
     Table II: results/stage4/synthetic_v1. Table III and Fig. 2: results/challenge/challenge_v1.
     Table IV: results/e4/synthetic_v1. Build Word and PDF with scripts/build_paper.py. -->

## Abstract

Shoppers talk to a virtual fitting-room mirror in short, context-dependent commands such as "try the second one" or "something cheaper". We treat the language side of such a system as three tasks: intent classification over 8 shopping intents, slot filling over 15 slot types, and resolution of references through dialogue state. We build an ontology, annotation guidelines and a template-generated English corpus of 1,629 utterances, split so that every test utterance comes from a template never seen in training. There, hand-written rules lead with 0.949 intent accuracy; TF-IDF classifiers reach 0.791–0.819 and a joint DistilBERT 0.872. On 162 requests written outside our templates, all models drop and the order changes: DistilBERT reaches 0.767 intent accuracy and the rules 0.691. For attribute words missing from the ontology, the rules and the conditional random field find none, while DistilBERT finds 51%; its overall slot F1 is nevertheless lower (0.780 against 0.838). In 300 simulated dialogues, 65% of turns cannot be executed without dialogue state. With state, 84–92% of turns succeed, but only 39–65% of whole dialogues do. All text used is synthetic, so no claim is made about real shoppers.

Keywords: natural language understanding, intent classification, slot filling, dialogue state tracking, reference resolution, fashion, virtual try-on

## Introduction

A voice- or text-driven fitting-room mirror must turn a request into an action: which garments to show, which one to render on the user, which attribute to change. Many requests depend on what is on screen ("the second one", "these jeans") or on the previous request ("cheaper") and cannot be understood in isolation. We ask four questions.

- **RQ1:** How accurately can different approaches identify intents in fashion-shopping requests?
- **RQ2:** Does a transformer improve intent and slot extraction over rules and TF-IDF baselines?
- **RQ3:** Does dialogue context improve the handling of follow-up requests?
- **RQ4:** What are the trade-offs between accuracy, task success and latency?

We contribute (1) a fashion-shopping ontology with 8 intents, 15 slots and canonical values, with annotation guidelines; (2) an annotated corpus split by template, with a leakage audit, and a separate 162-request challenge set; (3) a shared evaluation protocol with exact-span scoring and cluster bootstrap intervals; (4) a deterministic dialogue manager and simulator that score task success, reference resolution and clarification; and (5) a comparison of rules, classical models and a transformer under this protocol, including negative results.

## Related Work

**Joint intent detection and slot filling.** Chen et al. [1] fine-tune BERT [2] jointly for both tasks and report gains in intent accuracy, slot F1 and sentence-level frame accuracy on ATIS and Snips. Weld et al. [3] survey joint models, and Larson and Leach [4] survey 40 corpora for the two tasks. We use DistilBERT [5], a smaller distilled BERT, as the efficient transformer.

**Fashion and shopping dialogue.** SIMMC 2.0 [6] provides about 11,000 shopping dialogues over fashion and furniture with coreference and dialogue-state annotation. MMD [7] provides about 150,000 fashion shopper–agent sessions. Fashion IQ [8] collects relative captions between garment images ("darker", "longer sleeves"), the kind of language our CHANGE_ATTRIBUTE intent covers.

**Virtual try-on.** Diffusion models such as IDM-VTON [9] and CatVTON [10] render garments on a photograph of a person. We use CatVTON in the demonstration only; it is not evaluated here.

**Positioning.** In our search we did not find a public dataset that annotates single fashion try-on commands with intents, slots, canonical values and executable actions. This describes the limits of our search; it is not a verified research gap.

## Task and Ontology

![Pipeline from a user turn to an action. The blue components are evaluated in this paper.](paper/fig_pipeline.png)

Fig. 1 shows the pipeline, and Table I lists the intents with examples.

[TABLE] Intents and example requests
| Intent | Example |
|---|---|
| SEARCH_CLOTHING | "black shirts under 500 pounds" |
| TRY_ON_ITEM | "put the second one on me" |
| CHANGE_ATTRIBUTE | "do you have it in white?" |
| FILTER_PRICE | "something cheaper" |
| RECOMMEND_OUTFIT | "what goes with these jeans?" |
| COMPARE_ITEMS | "which is better, the first or the third?" |
| SELECT_ITEM | "I'll take the third" |
| SMALL_TALK_HELP | "what can you do?" |

The 15 slots describe the garment (category, color, style, size, material, pattern), its use (season, occasion), the price (minimum, maximum, relative), the item meant (position, reference) and the opinion expressed (attribute target, preference). Each slot has canonical values with synonyms, and some have relative values ("darker", "a size up"). Prices default to Egyptian pounds.

Two rules settle common ambiguities. A request that introduces garment attributes is a search with price slots, while one that changes only the price is FILTER_PRICE. "See it on me" is TRY_ON_ITEM, while "that one" is SELECT_ITEM. Each utterance maps to an action frame with symbolic targets such as "position 2", which the dialogue manager resolves to item identifiers.

## Data

**Synthetic corpus.** An AI assistant drafted 273 markup templates over the 8 intents, which are filled from the ontology lexicon. Rules add polite forms, keyboard typos and lower-case, unpunctuated text that imitates speech transcripts. Spans, values and action frames are known by construction. Splits are grouped by template: 1,116 training, 250 validation and 254 test utterances from 185, 45 and 42 templates. A character n-gram audit (cosine similarity of 0.90 or more to any training utterance) removed 8 validation utterances and 1 test utterance.

**Challenge set.** The second test set has 162 unique requests that do not come from our templates: 150 from a typed list supplied to the project, and 12 that appear only on supplied handwritten pages. The list states that its sentences were made casual "to mimic real input", and the authorship of both sources is unconfirmed, so we treat the set as synthetic and not as user data. It supplied the intents. An AI assistant mapped its slot labels to our guidelines before any model was run, without human review so far. No request reaches 0.90 similarity to a training utterance (maximum 0.87). Of 664 gold spans, 124 (19%) are words with no value in our ontology, such as "velvet" or "jumpsuit". The set was frozen with a checksum and evaluated once.

**Human data.** A protocol exists for collecting requests from people who have not seen the templates, with double annotation, but no such data had been collected when this paper was written.

## Methods

**E1, rules.** A longest-match gazetteer over the ontology lexicon, patterns for prices, ordinals and sizes, and ordered keyword rules for the intent. It produces no confidence score.

**E2, classical.** TF-IDF features (word 1–2-grams and character 2–5-grams) with logistic regression (E2a) or a calibrated linear support vector machine (E2b). Both share a conditional random field (CRF) for slots, with lexical, shape, context-window and lexicon-match features. Regularisation is tuned on validation data.

**E3, joint transformer.** DistilBERT with an intent head on the first token and a BIO slot head on the first sub-token of each word, trained on the sum of both cross-entropies. The learning rate was chosen on validation data from three values (1e-4, the upper edge of the grid). We train 5 seeds with early stopping and report mean and standard deviation. A configured BERT-base model was not run.

**E4, dialogue manager.** The state holds the displayed results, the active item, the try-on history, the last comparison, the last search constraints and the requested size. A resolver maps positions, deixis ("it", "the other one") and named garments to items, and a deterministic executor runs each frame on a synthetic catalogue of 480 items. The system asks for clarification when a reference cannot be resolved or when intent confidence is below a threshold τ tuned on validation dialogues.

**Demonstration.** The laptop version serves the models through a web interface in which commands are typed or transcribed locally with Whisper [11]. A 3D mannequin shows the active garment, and an optional service runs CatVTON, with the repaint region taken from a SegFormer clothes parser [12]. A public website runs a browser version of the rules and the dialogue manager. With the camera of the device or of a phone, it draws the selected garments on the person as flat shapes that follow body points found by MediaPipe, whose tracker is based on BlazePose [13]. These layers were checked for function only.

## Experimental Setup

We report intent accuracy and macro-F1, micro-averaged slot F1 with exact character spans, and frame accuracy (intent and full span set both correct). For dialogues we report turn success (the executed outcome equals the gold outcome), reference-resolution accuracy and whole-dialogue success.

Models are trained on the training split and tuned on validation data only. Utterances from one template share wording, so their errors are correlated; on the synthetic test we therefore resample templates, not utterances (2,000 bootstrap resamples), and we use paired differences between models. The challenge set has no template groups, so there we resample requests. In dialogue experiments we resample whole dialogues. We call a difference distinguishable when its 95% interval excludes zero; no correction for multiple comparisons is applied.

The simulator produces 300 test dialogues (1,652 turns) and 150 validation dialogues (798 turns) by a seeded random walk over intents with hand-written transition weights. Each turn is an annotated utterance from the matching split, accepted only if its gold frame can be executed in the current gold state.

**Availability.** Code, data splits and result files are at https://github.com/Gasser-ehab/AI-Powered-Smart-Holographic-Virtual-Fitting-Room-Mirror, which also links the demonstration website. Trained model weights are not included.

## Results

### Single turns on unseen templates

[TABLE] Synthetic test set (254 utterances, 42 templates)
| Model | Intent acc. | Macro-F1 | Slot F1 | Frame acc. | ms |
|---|---|---|---|---|---|
| E1 rules | 0.949 | 0.946 | 0.969 | 0.870 | 0.34 |
| E2a LR + CRF | 0.791 | 0.778 | 0.977 | 0.744 | 4.1 |
| E2b SVM + CRF | 0.819 | 0.816 | 0.977 | 0.768 | 14.2 |
| E3a DistilBERT | 0.872 ± 0.020 | 0.875 ± 0.021 | 0.911 ± 0.003 | 0.750 ± 0.026 | 15.6–16.6 |

Table II gives the results; ms is the median time per utterance on CPU. The rules lead on intent accuracy, by 0.157 over E2a (95% interval 0.051 to 0.278) and by 0.077 over DistilBERT (0.013 to 0.155). DistilBERT improves intent accuracy over E2a by 0.080 (0.005 to 0.170), but its slot F1 is 0.066 lower (−0.134 to −0.012). Its frame accuracy is not distinguishable from either E2 model. The slot deficit is concentrated in rare, lexicon-driven labels.

The classical classifiers fail on whole unseen phrasings. For example, 11 of 12 utterances of "show number 2 and number 4 side by side" were labelled SELECT_ITEM by E2. The rules, the lexicon and the templates share one author, so this test favours the rules by construction.

### Single turns on outside wording

[TABLE] Challenge set (162 requests outside our templates)
| Model | Intent acc. | Macro-F1 | Slot F1 | Frame acc. | Recall, known | Recall, new |
|---|---|---|---|---|---|---|
| E1 rules | 0.691 | 0.676 | 0.838 | 0.265 | 0.928 | 0.000 |
| E2a LR + CRF | 0.710 | 0.676 | 0.838 | 0.247 | 0.930 | 0.000 |
| E2b SVM + CRF | 0.735 | 0.699 | 0.838 | 0.265 | 0.930 | 0.000 |
| E3a DistilBERT | 0.767 ± 0.026 | 0.700 ± 0.036 | 0.780 ± 0.014 | 0.212 ± 0.028 | 0.876 | 0.511 |

Table III and Fig. 2 show that every model loses accuracy on wording from another source, and that the rules lose most: their intent accuracy falls by 0.26, against 0.08 for E2a and E2b and 0.11 for DistilBERT. DistilBERT is now more accurate than the rules by 0.075 (0.014 to 0.137) and than E2a by 0.057 (0.010 to 0.106). Its lead over E2b, 0.032 (−0.023 to 0.093), is not distinguishable, nor is any difference in macro-F1: the gain comes largely from the frequent SEARCH_CLOTHING intent, where it reaches 0.98.

The last two columns split slot recall by whether the ontology knows the word (known) or not (new). The rules cannot find unknown words, and the CRF, which relies on lexicon features, finds none of the 124 either. DistilBERT finds 51% of them, but it also marks more wrong spans (precision 0.75 against 0.94), so its slot F1 is 0.059 lower than that of both others (0.031 to 0.085 against each). Only 21–27% of requests are fully correct, and no difference in frame accuracy is distinguishable.

The most frequent intent error for every model is RECOMMEND_OUTFIT read as SEARCH_CLOTHING. SELECT_ITEM is the weakest intent (0.17–0.33), because requests such as "I'll take that green dress but in size M" resemble attribute changes. Excluding the 8 requests that fit more than one intent changes intent accuracy by less than 0.02 and keeps the order of the models.

![Generalisation from unseen templates to outside wording, with 95% bootstrap intervals.](paper/fig_generalisation.png)

### Does context help?

[TABLE] Simulated dialogues (300 dialogues, 1,652 turns)
| NLU | No state | With state | Context turns | Reference | Whole dialogue |
|---|---|---|---|---|---|
| Gold NLU | 0.347 | 1.000 | 1.000 | 1.000 | 1.000 |
| E1 rules | 0.306 | 0.923 | 0.944 | 0.962 | 0.647 |
| E2a LR + CRF | 0.278 | 0.843 | 0.865 | 0.923 | 0.393 |
| E2b SVM + CRF | 0.283 | 0.869 | 0.897 | 0.934 | 0.473 |
| E3a (seed 0) | 0.306 | 0.881 | 0.880 | 0.913 | 0.497 |

In Table IV, 1,079 of 1,652 turns (65%) are context turns. With state, turn success rises by 0.56–0.62 for every model. A context turn is defined as one whose outcome changes without state, so the stateless system fails all of them by definition. The informative numbers are how many of these turns the tracker recovers from imperfect NLU (86–94%) and how fast errors compound: only 39–65% of whole dialogues finish without an error. When each system carries its own state forward, DistilBERT's turn success (0.798) falls below that of E2b (0.823), although it is higher when the history is correct (0.881 against 0.869). This comparison uses one seed and was not tested.

**Clarification.** With a utility of +1 for a correct action, −1 for a wrong one and 0 for a question, validation selected no threshold for the E2 models. For DistilBERT it selected τ = 0.95, which lowered test utility from 0.768 to 0.709: wrong actions fell from 11.3% to 8.7% of turns, but 11.7% of turns became questions. We find no evidence that a confidence threshold helps under this cost.

### Latency

On the synthetic test all models answer in under 17 ms per utterance on CPU (Table II). In the challenge run the DistilBERT medians were 21–28 ms. Both are short enough for interactive use. Training takes 4–110 s for E2 and 9–19 min per DistilBERT seed.

## Discussion

### Answers to the research questions

**RQ1 and RQ2.** The ranking depends on where the test wording comes from. On our own templates the rules win; on outside wording DistilBERT has the highest intent accuracy and is the only model that recognises attribute words it was never given. It is not better on slots overall or on full frames. A practical design suggested by these results, which we have not tested, is a hybrid that uses the transformer for intents and unknown words and the lexicon for known ones.

**RQ3.** Dialogue state is necessary for about two thirds of simulated turns, and single-turn accuracy alone overstates how well a conversation goes. **RQ4.** Latency does not separate the models in practice; accuracy and error compounding do.

### Error analysis

On the synthetic test, spelling variation is the largest error category for DistilBERT (14–17 errors per seed). Misspelled utterances (29 of 254) reach only 0.38–0.41 frame accuracy for E1 and E2, because neither uses fuzzy matching. These categories were assigned automatically and have not been confirmed by a person.

### Comparison with existing work

Published results give context but are not comparable with ours, because the data, label sets and test conditions differ. Joint BERT reports 98.6% intent accuracy, 97.0% slot F1 and 92.8% frame accuracy on Snips, and 97.5%, 96.1% and 88.2% on ATIS [1]. Those benchmarks provide 13,084 and 4,478 training utterances [1], against our 1,116. Our splits are also designed to expose unseen wording. The relation between the metrics is similar: frame accuracy is the lowest of the three. The SIMMC 2.0 baselines reach up to 81.7% slot F1 and 94.5% intent F1 in dialogue state tracking, and 36.6% F1 in multimodal coreference [6]. Our reference resolution (0.91–0.96) is much higher because our task is easier: the candidates are an ordered list of known items, not objects in a scene, and simulated references are always resolvable.

### Limitations

- All results are on synthetic text. Performance with real shoppers is unknown.
- The rules, lexicon and templates share an author, which favours E1 on the synthetic test. The challenge set was labelled by one AI assistant without human review, its authorship is unconfirmed, and apart from SEARCH_CLOTHING (60) it has only 8–21 requests per intent.
- Test sets are small, and some labels are rare (PRICE_RELATIVE has 3 spans in the synthetic test).
- Dialogues are simulated with hand-written transitions, and the catalogue is synthetic. Dialogue results use one DistilBERT seed.
- BERT-base was not run, and the DistilBERT learning rate sits at the edge of its grid.
- The system is English only, although the intended setting is Egypt. Speech recognition errors were not measured.
- The synthetic test set was evaluated twice, because the first run exposed an error in shared value normalisation; its correction changed only the E2 value accuracy.

## Ethics and Privacy

Camera and microphone use requires explicit consent, and we neither store audio or images nor use them for training. The laptop version processes both in memory on the local machine, and its server refuses requests without consent. On the website, body tracking runs in the browser, but two kinds of data can leave the device. Video from a phone camera travels encrypted over the internet to the mirror screen, directly or, if that fails, as encrypted pictures through a public message service. Voice input uses the browser's speech recognition, which in some browsers sends audio to the browser maker. Every try-on image is labelled as a preview that does not guarantee fit. No sensitive attribute is inferred from appearance or voice. Typed input is always available, and users can undo a misunderstood command.

## Potential for Publication

The work is not ready for submission, because it has no human data. Suitable targets after that step are:

- **SIGDIAL**, whose calls cover task-oriented and multimodal dialogue systems, their evaluation, and corpora;
- the **Workshop on NLP for Conversational AI**, whose past editions include intent detection, slot filling and dialogue state tracking;
- **NILES**, a conference run by Nile University in Egypt with tracks on intelligent systems, as a regional venue.

Current scope, dates and indexing must be checked before choosing. The enhancements we consider required are: (1) a test set written by at least 10 people who have not seen the templates, with two human annotators and reported agreement; (2) human review of the challenge-set labels and error categories; (3) BERT-base and a current large language model as additional baselines; (4) all seeds in the dialogue experiments; (5) a test on a public dataset such as SIMMC 2.0; (6) a small user study with consent, including speech input; and (7) Arabic, at least for evaluation.

## Conclusion

On synthetic data, hand-written rules look best when test wording comes from the same authors, and lose that lead on wording from another source, where a jointly trained DistilBERT identifies intents more accurately and recognises about half of the attribute words missing from the ontology. No model is reliable on full frames there. Dialogue state is needed for about two thirds of simulated turns, and errors compound across a conversation. A confidence threshold for clarification did not pay off. The next step is a test set written and annotated by people.

## Author Contributions

All authors contributed to all parts of the work.

## References

1. Q. Chen, Z. Zhuo, and W. Wang, "BERT for joint intent classification and slot filling," arXiv:1902.10909, 2019.
2. J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova, "BERT: Pre-training of deep bidirectional transformers for language understanding," in Proc. NAACL-HLT, 2019, arXiv:1810.04805.
3. H. Weld, X. Huang, S. Long, J. Poon, and S. C. Han, "A survey of joint intent detection and slot-filling models in natural language understanding," arXiv:2101.08091, 2021.
4. S. Larson and K. Leach, "A survey of intent classification and slot-filling datasets for task-oriented dialog," arXiv:2207.13211, 2022.
5. V. Sanh, L. Debut, J. Chaumond, and T. Wolf, "DistilBERT, a distilled version of BERT: Smaller, faster, cheaper and lighter," arXiv:1910.01108, 2019.
6. S. Kottur, S. Moon, A. Geramifard, and B. Damavandi, "SIMMC 2.0: A task-oriented dialog dataset for immersive multimodal conversations," in Proc. EMNLP, 2021, pp. 4903–4912.
7. A. Saha, M. Khapra, and K. Sankaranarayanan, "Towards building large scale multimodal domain-aware conversation systems," in Proc. AAAI, 2018.
8. H. Wu, Y. Gao, X. Guo, Z. Al-Halah, S. Rennie, K. Grauman, and R. Feris, "Fashion IQ: A new dataset towards retrieving images by natural language feedback," in Proc. CVPR, 2021, pp. 11307–11317.
9. Y. Choi, S. Kwak, K. Lee, H. Choi, and J. Shin, "Improving diffusion models for authentic virtual try-on in the wild," in Proc. ECCV, 2024, arXiv:2403.05139.
10. Z. Chong, X. Dong, H. Li, S. Zhang, W. Zhang, X. Zhang, H. Zhao, D. Jiang, and X. Liang, "CatVTON: Concatenation is all you need for virtual try-on with diffusion models," in Proc. ICLR, 2025, arXiv:2407.15886.
11. A. Radford, J. W. Kim, T. Xu, G. Brockman, C. McLeavey, and I. Sutskever, "Robust speech recognition via large-scale weak supervision," arXiv:2212.04356, 2022.
12. E. Xie, W. Wang, Z. Yu, A. Anandkumar, J. M. Alvarez, and P. Luo, "SegFormer: Simple and efficient design for semantic segmentation with transformers," arXiv:2105.15203, 2021.
13. V. Bazarevsky, I. Grishchenko, K. Raveendran, T. Zhu, F. Zhang, and M. Grundmann, "BlazePose: On-device real-time body pose tracking," arXiv:2006.10204, 2020.
