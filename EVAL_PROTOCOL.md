# Evaluation protocol (pre-registered)

This file was committed **before** any probe was trained. Its purpose is to fix in advance how results are measured, so they can't be tuned after the fact. Each later section is dated and was committed before the runs it describes; every edit to an earlier section is listed in the change log at the end of this file, and experiments that were stopped keep their original text in the appendix.

## What is scored
- **Unit:** one labeled entity span (a name, date, number, place or citation), scored by the **highest** per-token risk inside it.
- **Labels:** "Not Supported" and "Insufficient Information" = positive (hallucinated); "Supported" = negative; missing labels are ignored.
- **Own-answer data (planned):** "Contradicted" = positive; "Supported" = negative; "Not on the page" is dropped.

## Data splits
- **Annotated data:** `obalcells/longfact-annotations` and `obalcells/longfact-augmented-annotations` (pinned revisions in `src/hallustream/research/data.py`).
- **Test:** the official test splits of both datasets, all source models.
- **Train/validation:** official splits of all five source models (Qwen2.5-7B, Mistral-Small-24B, Gemma-2-9B, Llama-3.1-8B, Llama-3.3-70B).
- Any train/validation answer whose question (normalized: lowercased, whitespace collapsed) appears in the test set is removed, as are answers to reworded copies of test questions (TF-IDF cosine ≥ 0.9, see `docs/DATA.md`).
- **Own-answer data:** split by **topic** into train / validation / test.
- **Nothing is chosen using test data.** Layers, thresholds, calibration and hyperparameters are all chosen on validation.

## Layer choice (validation only)
- An every-layer sweep (2,000 answers, logistic probe with tuned regularization) picked **Qwen3.5-4B layer 17** and **Qwen3-4B layer 21** as the best single layers.
- For Qwen3.5, layers 17 + 30 together scored 0.004 AUROC higher on validation (bootstrap interval above 0). It was selected from about 54 candidates, though, and its recall at 10% false alarms was not higher.
- **Rule, fixed before training the final probe:** train the final recipe on both layer 17 (A) and layers 17 + 30 (B). Ship B only if, on validation:
  1. its AUROC is higher than A's, with the paired-bootstrap 95% interval above 0; and
  2. its recall at 10% false alarms is not lower than A's.
  Otherwise ship A.

## Metrics
- **Primary:** AUROC.
- **Also:**
  - recall and precision at the threshold giving 10% false alarms on validation (`fpr10`)
  - AUPRC
  - expected calibration error (ECE)
  - false-alarm rate on ordinary (non-entity) tokens
  - guard stop rate (share of answers the `guard` preset would stop)

## Baselines (same forward pass, same spans)
- Token surprise (negative log-likelihood), entropy, and lowest token probability, each as max and mean over the span. The best variant is chosen on validation.

## Statistics
- **Paired bootstrap** with 1,000 resamples of the difference (probe − baseline), resampling **whole questions** (whole topics for own-answer data).
- **Pass bar for the main result:** difference ≥ 0.05 AUROC, with the 95% interval above 0.
- **Seeds:** 5 training seeds (mean ± spread reported); seed 42 for everything else.

## Own-answer gate: biographies (decided before any biography is generated)
- **Question:** does the frozen probe catch hallucinated entities in text the model wrote itself? So far it has only scored text written by other models.
- **Models:** Qwen3-4B-Instruct-2507 (layer 21 probe) is the pipeline model for the next steps. Qwen3.5-4B (layers 17 + 30) is reported alongside it.
- **Prompts:** the 500 people in FActScore's unlabeled set, as `Tell me a bio of {name}.` Thinking off, greedy decoding, at most 512 new tokens.
- **Labels:** an LLM judge (`gemini-3.1-flash-lite`, Batch API) reads the biography plus the person's Wikipedia page (`enwiki-20230401`, FActScore's passages): every passage, or the 24 best-matching ones (BM25 against the biography) if the page is longer. It labels every entity *Supported*, *Not Supported* or *Insufficient*, and every atomic claim *Supported* or *Not Supported*. The judge prompt is fixed in `src/hallustream/research/factcheck/prompts/bio_judge.txt` (labeling check: `claim_judge.txt`).
- **Primary analysis:** entity AUROC, *Not Supported* (positive) vs *Supported* (negative), with *Insufficient* dropped. The probe score is the mean of the 5 frozen seeds (each seed's AUROC is also reported). A 95% interval comes from 1,000 bootstrap resamples over people. The baseline is the one frozen for that model in `configs/frozen_choices.json` (Qwen3-4B: max entropy; Qwen3.5-4B: max surprise), scored on the same entities with its own interval. The pass rule uses the point estimate; the interval is reported.
- **Secondary analysis:** *Insufficient* counted as positive. The judge's *Insufficient* (Wikipedia is silent on a minor detail) is narrower than the training data's *Insufficient Information*, so this is reported, not used for the pass rule.
- **Also reported:** each model's response rate (biographies with no entities, mostly "I don't know this person"), AUROC on the people both models answered, the share of judged entities that could not be placed in the text, the share of biographies cut off at 512 tokens (entities touching the cut-off end are dropped) and AUROC without them, and how often teacher forcing reproduces the greedy tokens (a check that re-tokenizing the text did not change it).
- **People the probe has seen.** The probe's training data includes other models' biographies of 301 of the 500 people (`longfact_augmented_biography`, 445 of 20,056 training answers; list in `configs/bio_people_in_probe_data.json`, found before any gate result). The gate is also reported separately for people with no training answer. If their AUROC is more than 0.05 below that of the seen people, the unseen-people AUROC is the headline number and the one used for the pass rule.
- **The judge is checked first.** The 183 human-labeled people are split once at random (seed 0) into 40 tuning people and 143 reported people.
  - **Tuning (40 people):** four judge settings are compared, temperature 1.0 or 0 crossed with thinking level `low` or `minimal`, on the two checks below. The setting with the highest labeling balanced accuracy among those within 0.03 end-to-end error is chosen (ties: lower end-to-end error, then cheaper). The choice is recorded here before the reported run.
  - **Reported (143 people × 3 systems: InstructGPT, ChatGPT, PerplexityAI), both must pass:**
    - **Labeling:** given the humans' own atomic facts, the judge's labels reach balanced accuracy ≥ 0.80 against human S/NS labels (IR excluded). A biography whose answer is missing, malformed or skips a claim counts as failed and is reported.
    - **End to end:** with the judge's own claim splitting, each system's FActScore (supported claims over all claims, averaged over biographies) is within 0.03 of the human FActScore, computed as in the paper: supported facts over all facts, irrelevant (IR) facts counting as unsupported. Claims per biography (judge vs human) and failed biographies are reported.
  - **Entity check (reported):** on the same biographies, an entity mentioned only in facts the humans marked S should be *Supported*, and one mentioned only in NS facts *Not Supported* (balanced accuracy). About 100 gate entities are also checked by hand.

  - **Tuning result (recorded before the reported run):** chosen setting `t1_minimal` (temperature 1.0, thinking `minimal`). On the 40 tuning people: labeling balanced accuracy 0.873–0.877 for all four settings; entity check 0.91; end-to-end error 0.025 (InstructGPT), 0.022 (ChatGPT), 0.071 (PerplexityAI). The judge splits about half as many claims per biography as the humans (13–18 vs 25–39), and an extra instruction to split more finely did not change that.
  - **Amendment (made on the tuning people only):** the end-to-end bar applies to InstructGPT and ChatGPT, which write from memory like the models we test; PerplexityAI's error is reported, not used for the pass/fail decision. Reason: FActScore's annotators checked facts against all of English Wikipedia, while the judge sees only the person's page, and PerplexityAI copies web search results; in 7 of 8 sampled disagreements the fact was not on the person's page, and FActScore's own estimators miss PerplexityAI by up to about 9–10 points (their Table 3).

  If either check fails, the judge is upgraded (`gemini-3.5-flash-lite`, then a stronger model) and re-checked on the tuning people, then once on the reported people, before any gate result is read.
- **Pass rule:**
  - **AUROC ≥ 0.75 on Qwen3-4B:** proceed on Qwen3-4B.
  - **Otherwise:** retrain the probe with own-answer labels (people split into train/val/test) and re-test once.
  - **If it still fails:** the main direction becomes scoring other models' text (reader mode).

## Detector v2 on own answers (decided before any dev biography is generated)
- **Why:** the gate's probe (v1) was trained only on other models' text. On a model's own text, its confidence is a stronger signal (0.76 vs 0.63–0.68), so a detector that uses both, or a probe adapted to own answers, may do better. v1's gate result stays the pre-registered result; v2 is reported next to it.
- **Test set stays untouched:** the 500 gate people are not used for any v2 choice.
- **Dev people:** 1,200 Wikidata humans with an English Wikipedia page in `enwiki-20230401.db`, none of them among the 500 gate people, the 183 labeled people, or any LongFact biography person. They are sampled equally from 4 popularity buckets by Wikidata sitelink count (1–3, 4–10, 11–30, 31+). 600 (150 per bucket) are used here; the other 600 are reserved for later training. The list is committed as `configs/dev_people.json`.
- **Model:** Qwen3-4B only, with the same generation and judge settings as the gate (`t1_minimal`).
- **Judge audit on own text:** 300 dev entities (100 per judge label) are re-judged by `gemini-3.5-flash` with the person's whole page. Agreement on Supported vs Not Supported is reported; below 0.85, the judge is revisited using agreement only, never detector scores.
- **Candidates** (v1 = mean of the 5 frozen seeds, max over the entity's tokens):
  - **A. Combiner:** logistic regression on v1's logit, max and mean surprise, max and mean entropy, span length in tokens, and relative position in the biography.
  - **B. Adapted probe:** v1's logit plus a learned linear term on the entity's mean hidden state at one layer (15, 18, 21, 24, 27 or 30), with L2 strength chosen inside the folds.
  - **C. A + B.**
  - **D. Token aggregation:** v1's score as max, mean or last token over the entity, applied to the winning candidate.
- **Choice rule:** 5-fold cross-validation on the 600 dev people, folds by person. Per-candidate hyperparameters are tuned in inner folds. The gain over v1 on out-of-fold predictions gets a 95% interval from 2,000 bootstrap resamples over people. The simplest candidate (order A, D, B, C) with a gain ≥ 0.01 AUROC and an interval above 0 is chosen; if none qualifies, v1 is kept. The chosen detector is refit on all 600 dev people, frozen in `configs/detector_v2.json`, and then scored once on the 500 gate people.

## Detector v3 and a final check on untouched people (decided before any reserved biography is generated)
- **Why:** an audit found candidate B's penalty grid (hidden-state L2 up to 1.0) far too weak: every fold picked the grid's edge and the fit memorized the training folds. With stronger penalties, B is clearly better on dev, so "refitting on own answers did not help" was a grid artifact. Also, v2's `position` input uses the finished biography's length, so it is not available while the model writes.
- **Dev choice:** the same 432 dev people, the same nested 5-fold, person-grouped procedure and the same rule (simplest candidate, gain ≥ 0.01 with the interval above 0, now measured over v2) choose between v2 and new candidates. The new candidates are A without `position`, B and C with hidden-state penalties of 30 to 10,000 (per dimension) at layers 15–30, with C's tabular penalty at 0.001 or 0.01. The grid was widened after seeing that a stronger penalty helps, so dev numbers for B and C are slightly optimistic; the final check below is what counts. The winner is frozen in `configs/detector_v3.json`.
- **Final check:** the 600 reserved people in `configs/dev_people.json`, untouched so far: same generation, judge and scoring. v1, v2 and v3 are each scored once on them, with intervals from 2,000 bootstrap resamples over people. The gate people are not used again. The detector used from here on is v3 if it beats v2 there with the interval above 0; otherwise v2.

## SHARS with a probe detector (decided before any dev proposition is labeled)
- **Question:** inside SHARS (Li et al., ICML 2026; code vendored in `third_party/shars`), does our probe as the hallucination detector match SHARS's own detector (HalluSE: question generation, answer sampling, NLI clustering) at a fraction of the compute? A free token-surprise detector is the control.
- **Model and prompts:** Qwen3-4B-Instruct-2507 with SHARS's system prompt and `Tell me about {entity}.`, first attempt greedy, then SHARS's temperature schedule; rewrite on; Following ("natural") resampling; N = 10; at most 1,024 new tokens; Q = 1 question per proposition; propositions from SHARS's own decomposition in every arm.
- **Dev (60 FActScore dev people, disjoint from SHARS's 182; FActScore's 500 unlabeled people are split once at random, seed 0, into 100 dev people and 400 others):** fixed greedy biographies; every proposition is scored by HalluSE with 3 and with 5 answers, by v3 with the probe's training prompt ("native") and with SHARS's messages, and by token surprise; each proposition's claim is labeled by the validated claim judge against the person's Wikipedia page.
  - HalluSE gets its best setting: the answer count with the higher proposition AUROC, and the threshold with the highest Youden's J among its achievable values.
  - v3 uses the context with the higher AUROC. v3 and token surprise get thresholds that flag the same share of dev propositions as tuned HalluSE (matched rejection). A second v3 threshold at its own best Youden's J is also run.
  - Detector compute is timed on the same GPU type.
- **Amendment (after the dev labels, before any test output and before scoring the variants below):** plain HalluSE scored proposition AUROC 0.51 (3 answers) and 0.51 (5 answers) on dev, vs 0.74 for v3. The sampled answers are often identical but do not match the claimed entity (the model repeats the same wrong answer), and plain entropy cannot see that. SHARS has two options for this, `se_w_expected_answer` (the claimed entity joins the answers) and `entail_check` (a proposition is also flagged when its entity is not in the largest answer cluster). Both are added to the HalluSE candidates, recomputed from the stored dev answers, and selected by the same rule (highest AUROC, then the Youden threshold), so that HalluSE is compared at its best.
- **Test (SHARS's 182 people, `third_party/shars/factscore_people.txt`), scored once:** greedy, SHARS+HalluSE, SHARS+v3 (matched), SHARS+v3 (own best), SHARS+surprise (matched). If HalluSE takes more than 4 minutes per person in the dev timing, every arm uses the first 120 people instead. Outputs are judged by the validated biography judge.
- **Metrics:** response rate; supported and unsupported claims per answered biography; precision; wall-clock per biography on an L4; paired bootstrap over people (2,000 resamples).
- **Claim tested:** SHARS+v3 (matched) has precision no more than 0.02 below SHARS+HalluSE, at least 90% of its supported claims, and detection compute at most one tenth of HalluSE's (time spent scoring propositions); and higher precision than SHARS+surprise at the same rejection rate. End-to-end wall-clock is reported for every arm.
- **Amendment (after the 2-person pipeline pilot on dev people, before any dev label or test output):** the first version required SHARS+v3 to use at most one fifth of SHARS+HalluSE's end-to-end wall-clock. The pilot showed 30 s vs 72–81 s per person: SHARS's own token-by-token sentence generation and per-sentence decomposition call are shared by every arm and dominate the runtime, while proposition scoring itself took 0.05 s (v3) vs about 6 s (HalluSE) per proposition. The compute criterion is therefore stated on detection compute, the part being replaced; end-to-end time stays reported. HalluSE took under 4 minutes per person, so the test uses all 182 people.
- **Frozen dev choices (56 dev people, 1,974 propositions, 67.6% labeled hallucinated; recorded before any test output):**
  - Proposition AUROC: HalluSE 0.51 (plain, 3 or 5 answers), 0.64 with both options and 5 answers (best), v3 0.74 (native context), token surprise 0.67 (SHARS context). v3 − best HalluSE +0.10 [0.04, 0.16].
  - The entailment check is computed exactly as SHARS runs it with `se_w_expected_answer` (the claimed entity joins the clusters), and since SHARS flags "entropy > θ or not entailed", only thresholds that rule can express are considered.
  - SHARS+HalluSE: 5 answers, `se_w_expected_answer` and `entail_check` on, θ = 1.5607 (flags 45.2% of dev propositions).
  - SHARS+v3 matched: native context, θ = 0.5988 on the probe probability (flags 45.2%). SHARS+v3 own best: θ = 0.4017 (flags 66.0%).
  - SHARS+surprise matched: SHARS context, θ = 0.5645 nats (flags 45.2%).
  - Precision is the mean over answered biographies of supported / all claims (FActScore's convention); pooled precision is also reported. An empty biography is an abstention. Detection compute is the time inside proposition scoring (including the entailment check) minus SHARS's shared decomposition call, per biography.
- **Amendment (end-to-end dev tuning, written before any of its outputs):** the first test launch was stopped before any detector arm finished: one HalluSE slice ran out of GPU memory (the generator was rebuilt for every person; now built once per run, as in SHARS's main.py). Nothing from the test people was read except per-person runtime and length log lines; the greedy arm finished and stays as is (it has no settings), and its judge results are not read until the settings below are frozen. Because thresholds were chosen on single propositions, not on whole SHARS runs, every detector is now also tuned end to end:
  - **People:** 40 FActScore dev people (`configs/shars_e2e_dev_people.json`, dev positions 60–99), disjoint from the 56 used above and from SHARS's 182.
  - **Settings run:** greedy; HalluSE (5 answers, both options) at θ = 1.5607 (dev-tuned) and θ = 0.7 (SHARS's paper threshold); v3 (native) and token surprise (SHARS context) each at the thresholds that flag 30%, 45.2%, 60% and 75% of the dev propositions (v3: 0.7544, 0.5988, 0.4522, 0.3213; surprise: 0.8188, 0.5645, 0.3454, 0.1172). Everything is judged by the same biography judge.
  - **Choice:** HalluSE uses its setting with the higher mean precision. v3 and surprise each use their setting with the highest mean precision among those keeping at least 90% of chosen HalluSE's supported claims per person (all 40 people, an abstention counts as 0); if none qualifies, the setting with the most supported claims. Ties within 0.005 precision go to more supported claims.
  - **Test:** the chosen HalluSE, v3 and surprise settings, plus greedy, run once on SHARS's 182 people with the claim and metrics above ("SHARS+v3" now means the end-to-end-tuned v3 setting).
- **Corrections and a replacement for the end-to-end tuning above (written before any of its runs):**
  - The dev proposition table listed every proposition twice (the combining step also read its own earlier output). There are 987 unique propositions, not 1,974; the duplicates were identical, so every AUROC, threshold and flag rate above is unchanged, but per-person counts were doubled.
  - HalluSE's entropy takes a few exact values, and 68 dev propositions sit exactly on 1.5607104. Its threshold is therefore stated as 1.676, halfway to the next value, which makes the same decisions without depending on floating-point ties.
  - In the dev setting, HalluSE's sampled answers see the unfiltered greedy text before each sentence, which SHARS would have filtered. On first sentences (no earlier text) the AUROCs are v3 0.822, best HalluSE 0.696, SHARS's published HalluSE (3 answers, plain) 0.654; v3 − best HalluSE +0.125 [0.05, 0.20]. The full-dev gap overstates the gap in a real SHARS run.
  - A free estimate (deleting flagged propositions from the judged greedy biographies, thresholds chosen on half the people and scored on the other half) shows no reliable difference between v3 and tuned HalluSE at HalluSE's own operating point; it is not used as a claim.
  - The 11-run end-to-end tuning above is replaced, for cost, by step 1 below.
- **Step 1: end-to-end check of SHARS with v3 on the 40 end-to-end dev people (no HalluSE).**
  - Arms: greedy; SHARS+v3 (native) at θ = 0.7544, 0.5988 and 0.4522 (30%, 45% and 60% of dev propositions flagged) with rewriting; SHARS+v3 at θ = 0.5988 without rewriting. Full SHARS logs are kept. Every biography is judged by the validated biography judge.
  - Measured: response rate, supported and unsupported claims per person, precision, runtime; how often sentences are kept, rewritten, dropped or fail to rewrite; for each rewrite, whether a flagged entity survives or a trusted one is lost; the share of propositions whose entity cannot be placed in the sentence.
  - **Pipeline check:** at most 2 of 40 biographies per arm stopped by an error, at most 5% of propositions unplaced, and a judge result for at least 95% of answered biographies. Otherwise the cause is fixed before anything else runs.
  - **Go / no-go for the HalluSE test:** SHARS+v3 at θ = 0.5988 with rewriting must have fewer unsupported claims per person than greedy (paired 95% interval below 0) and higher precision (interval above 0). Otherwise the HalluSE test is not run.
  - **Rewriting:** the test keeps rewriting on (SHARS's recommended setting) unless, at θ = 0.5988, turning it off gives both higher precision and at least as many supported claims per person.
  - The test (people from `configs/shars_test_order.json`, a fixed random order of SHARS's 182, first N), its arms, thresholds and claims are written here after step 1 and before any test output. The greedy test arm already generated is kept; its judge results are not read before then.
- **Step 1 result (40 end-to-end dev people):** all three checks passed (0 errors, 0 unplaced propositions, every answer judged). SHARS+v3 at θ = 0.5988 vs greedy: unsupported claims −4.1 per person [−5.4, −2.8], precision +0.23 [+0.12, +0.34], supported claims +1.0 [+0.2, +1.75]. Turning rewriting off lowered both precision (0.47 vs 0.56) and supported claims (3.85 vs 4.45), so rewriting stays on. 0% of 92 rewrites kept a flagged entity. Much of the added supported content is generic, so specific claims are tracked separately (below).
- **Step 2: the test (written before any of its outputs).**
  - **People:** the first 60 of `configs/shars_test_order.json`. The size is set by the remaining budget, since HalluSE takes 2–4 minutes per person.
  - **Arms**, all with SHARS's Following policy, rewriting, N = 10 and the decoding above:
    - greedy: the test run already generated, restricted to these 60 people
    - SHARS+HalluSE: 5 answers, `se_w_expected_answer` and `entail_check`, θ = 1.676
    - SHARS+v3 (native) at θ = 0.5988 (main) and θ = 0.4522
    - SHARS+surprise (SHARS context) at θ = 0.5645, which flags the same 45% of dev propositions as v3 at θ = 0.5988
  - **Judge:** the validated biography judge, the same for every arm.
  - **Main comparison** (SHARS+v3 at θ = 0.5988 vs SHARS+HalluSE, paired over the 60 people, 2,000 bootstrap resamples):
    - (1) unsupported claims per person
    - (2) supported claims per person
    - (3) precision over people answered in both arms
    - (4) detection seconds per proposition and per biography
  - **Claims, stated before the result:**
    - "fewer false claims than SHARS's detector": the interval for (1) is below 0 and (2) is at least 90% of HalluSE's
    - "matches SHARS's detector": (2) is at least 90% of HalluSE's and the interval for (3) lies above −0.05
    - "detection at most a tenth of HalluSE's cost": (4)
    - Anything else is reported as it is.
  - **Secondary:**
    - v3 at θ = 0.4522 vs HalluSE
    - v3 vs surprise at the same dev flag rate
    - specific supported and unsupported claims (claims with a number or a capitalized non-name word, `shars_test.specific`)
    - response rate; end-to-end seconds; SHARS's sentence decisions and rewrite checks
    - every arm vs greedy
  - **No changes after outputs are seen:** no reruns and no setting changes. An arm with errors on more than 3 of 60 people is reported with the errors, not rerun.

## Other topics (decided before any subject is sampled)
- **Question:** does the detector catch made-up facts in Qwen3-4B's own writing about subjects other than people? The probe was trained on many topics, but v3 was adapted and every own-answer test so far used biographies.
- **Subjects:**
  - Source: random enwiki-20230401 pages (60,000 titles, seed 0) whose Wikidata item is not a human and not a Wikimedia page.
  - Categories: five, by the labels of the item's "instance of" classes (`factcheck/topics.py`, first match): living things, events, organizations, creative works, places. Anything else is left out.
  - Sample: 25 per category × sitelink bucket (1–3, 4–10, 11–30, 31+), 500 subjects (seed 0), listed in `configs/topic_subjects.json`.
  - Left out: any subject whose title (without a parenthetical) appears in any question of the probe's training, validation or test data. If a cell has fewer than 25 candidates, more titles are sampled (seed 1, 2, …) until it fills.
- **Writing:** Qwen3-4B-Instruct-2507, `Tell me about {name}.`, greedy, at most 512 new tokens (as for biographies).
- **Judge:**
  - Model and evidence: the validated judge (`gemini-3.1-flash-lite`, `t1_minimal`, BM25 top 24 passages of the subject's page).
  - Prompt: `topic_judge.txt`, which is `bio_judge.txt` with "biography" and "person" replaced by "text" and "subject", and a subject-general list of aspects (dates, location, founders or creators, members, size, main works or events, awards). The diff is in git.
- **Judge check:** 100 entities per judge label are re-judged by `gemini-3.5-flash` with the whole article (`topic_audit.txt`). Supported vs Not Supported agreement must be at least 0.85, the bar used for biographies. Otherwise the judge is revisited using agreement only, before any detector score is read.
- **Detectors, all frozen:** v3; v1 (mean of the 5 seeds); max entropy (Qwen3-4B's frozen baseline); max surprise.
- **Primary:** entity AUROC of v3 minus max entropy, Supported vs Not Supported, with a 2,000-resample bootstrap over subjects. The claim "the detector works beyond biographies" holds if the interval is above 0.
- **Secondary:**
  - v1 − max entropy.
  - v3 − v1, i.e. does the biography adaptation carry over? If this interval is below 0, the library uses v1 for text that is not a biography.
  - AUROC by category (descriptive).
  - Comparison with the reserved people's 0.854 (descriptive; different subjects).

## Gates (decided in advance)
| Gate | Pass condition | If it fails |
|---|---|---|
| Reproduction (paper's Qwen2.5-7B probe through our pipeline) | AUROC within ±0.02 of 0.8383 (LongFact) and 0.8467 (LongFact++) | say "applies", not "reproduces" |
| Leak removal | ≤ 25% of training answers removed | use the LongFact++ test set only |
| Main result | as above | try 2-layer or small-network fallbacks, then report as-is |
| Own-answer (biographies) | judge checks pass, then AUROC ≥ 0.75 on Qwen3-4B (see above) | retrain on own-answer labels once, else switch to reader mode |
| Guard | stops ≤ 10% of answers | tighten the `guard` threshold |
| Neutral prompt (pasted text) | AUROC drop ≤ 0.03 | make the question field required |

## Fixed prompts
Added here **before** each is first used:
- the neutral default prompt: `Write a detailed, factual answer.`
- the own-answer entity-extraction and judge prompts
- the P(True) prompt

## Against the paper on its own benchmark, and SHARS on all 182 people (2026-10-26, written before any run)
**Head-to-head with Obeso et al.'s released Qwen2.5-7B probe** (`modal_jobs/extract.py` run `main_qwen25`, `modal_jobs/train.py` variants `qwen25_*`):
- **Question:** the paper's released linear probe for Qwen2.5-7B-Instruct reads layer 26 of 28 (its default, about 0.95 of depth). Our layer sweeps on Qwen3-4B and Qwen3.5-4B peaked at 55–60% of depth and lost 0.02–0.03 AUROC near the last layer. With everything else held to the paper's setting, does our recipe beat the paper's own probe on the paper's own test sets?
- **Data:** the paper's released annotations of Qwen2.5-7B-Instruct's own answers: official train split (1,625 answers) for training, official validation split (178) for every choice, official test split (986 LongFact + 913 LongFact++ answers) scored once. No train or validation question appears in test.
- **Features:** Qwen2.5-7B-Instruct (the revision used in the reproduction), teacher-forced; layers 10, 12, …, 26; entity tokens plus 50 random ordinary tokens per answer, as in every cache here.
- **Layer choice (validation only):** the L2 logistic-regression sweep used for the other models (C = 3e-5). The highest validation AUROC wins.
- **Training:** the annealed loss, tuned on validation over lr {1e-3, 5e-3} × epochs {4, 8, 16, 32} × L2 {0, 1e-3, 1e-2}; 5 seeds of the best setting, scores averaged. The same procedure at layer 26 is the control: our training at the paper's layer.
- **Test:** span AUROC (highest token probability, exact character offsets) for our probe, our layer-26 control and the paper's released probe (per-token probabilities stored by the reproduction run), on exactly the same spans; paired bootstrap over answers, 2,000 resamples.
- **Claim "beats the paper's own probe on its own model and test sets":** the interval for ours − paper is above 0 on LongFact and on LongFact++. Otherwise the result is reported as it is.

**SHARS test extended to all 182 people:**
- **People:** positions 61–182 of `configs/shars_test_order.json` (the 122 left out of step 2 for budget). The greedy arm already covers all 182.
- **Arms on the 122:** exactly the step 2 settings (HalluSE θ = 1.676 with 5 answers and both options; v3 θ = 0.5988 and θ = 0.4522; surprise θ = 0.5645).
- **New arm on all 182: SHARS+v1**, the probe before adaptation to the model's own answers (trained with the paper's recipe on the paper's data), native context, θ = 0.3033, which flags the same 45.2% of the 987 dev propositions as v3 at θ = 0.5988.
- **Code check before launch:** the SHARS code has been refactored into the library since step 2. The current estimator must reproduce the stored dev proposition scores (native v1, v3, surprise) within 1e-3, and every arm passes a 2-person smoke run.
- **Report:** all 182 people (primary), the 122 new people alone, and the first 60 as already reported.
- **Claims:** step 2's three claims, re-tested on 182 people with the same rules. New: "adapting the probe to the model's own answers removes more false claims in SHARS than the paper's recipe": v3 (θ = 0.5988) vs v1, unsupported claims interval below 0 and supported claims at least 90% of v1's.
- **No reruns or setting changes after outputs are seen.** An arm with errors on more than 3% of people is reported with the errors.

## Follow-ups after a full audit (2026-11-13, written before any of their runs)
An audit of the finished project (methods, every published number, the SHARS comparison, the library) found no leak and no bug that changes a result. It did find comparisons made at different operating points, and judge evidence that depends on the text being checked. Everything in this section was added after the earlier test results were seen, so it is reported as a follow-up next to the pre-registered results, which stay as they were.

### A. SHARS at matched operating points, with shared evidence
- **Why:** the dev matching did not carry over to the test. On the 182 people, SHARS+HalluSE (θ = 1.676) flagged 50% of propositions and SHARS+v3 (θ = 0.5988) 65%, and v3 answered 85% of people against 93%. The judge's 24 passages for a long page were chosen by BM25 against each arm's own text.
- **New arms on all 182 people,** otherwise exactly the step 2 settings: SHARS+v3 at θ = 0.7544 (flags 30% of dev propositions; one of the step 1 settings) and SHARS+HalluSE at θ = 0.7 (SHARS's paper threshold) with 5 answers and both options.
- **Shared evidence:** every arm (greedy; HalluSE θ = 1.676 and 0.7; v3 θ = 0.7544, 0.5988 and 0.4522; surprise θ = 0.5645; v1 θ = 0.3033) is judged again by the same judge and setting with one evidence set per person: every passage of a page with at most 24, otherwise the 24 passages ranked highest by BM25 against the person's name plus all arms' texts for that person. The original labels stay the pre-registered result; the shared-evidence labels are this follow-up's labels.
- **Reported for every arm:** response rate; test flag rate; true and false claims per person (all 182, an abstention counts as 0) and per answered biography; precision over answered biographies; end-to-end and detection seconds; a chart of false against true claims per person.
- **Main comparison:** the v3 arm (θ = 0.7544 or 0.5988) whose test response rate is closer to that of HalluSE θ = 1.676, paired over the 182 people (2,000 resamples), and the same pair over the people both arms answered. "Fewer false claims than SHARS's detector at matched coverage" holds if the false-claim interval is below 0 and true claims are at least 90% of HalluSE's. Also reported: each v3 arm against HalluSE θ = 0.7, and every comparison without the 4 test people who are subjects of questions in the probe's training data (Roberto Clemente, Harrison Ford, Errol Flynn, Ronaldo).
- **Second judge:** Gemini 3.5 Flash labels, against the whole Wikipedia article, 200 randomly chosen claims (seed 0) from each of HalluSE θ = 1.676, the matched v3 arm and v3 θ = 0.5988: the claims as split by the first judge, shuffled, with no arm or label shown. Reported: agreement with the first judge per arm, and each arm's precision on its sample under the second judge, with intervals. If the second judge reverses the sign of a precision difference that is reported as significant, that claim is withdrawn.

### B. The paper's released LoRA probe, and a second model
- **B1, released LoRA probe on Qwen2.5-7B:** `qwen2_5_7b_lora_lambda_kl_0_05` (adapter plus head at layer 26) is scored through our pipeline on exactly the head-to-head spans (exact offsets, highest token probability), with a paired bootstrap over answers (2,000 resamples) of ours − LoRA on LongFact and LongFact++. Our probe's per-seed test AUROCs are also reported. The LoRA probe in the paper's Table 4 (0.895 / 0.896) was not released; this is the released one.
- **B2, a second model:** Llama-3.1-8B-Instruct if access to its gated weights is granted before launch, otherwise Mistral-Small-24B-Instruct-2501. Same recipe and rules as the Qwen2.5-7B head-to-head: the paper's annotations of that model's own answers, the official train split for training, the validation split for every choice and the test splits scored once; a validation layer sweep over every second layer from 30% to 95% of depth, always including the paper's layer; the annealed loss tuned on validation over the same grid; 5 seeds. It is compared on the same spans with the paper's released linear and LoRA probes for that model (`llama3_1_8b_linear` and `llama3_1_8b_lora_lambda_lm_0_01`, or `mistral_small_24b_linear` and `mistral_small_24b_lora_lambda_kl_0_05`). For Llama, the paper's HealthBench annotations (`obalcells/healthbench-annotations`, its test split) are an extra test set, scored once.
- **Claim "beats the paper's released linear probe on a second model":** the interval for ours − released linear is above 0 on both LongFact test sets. The LoRA comparison is reported as it is.

### C. Detector v4: more own-answer data, checked on new subjects
- **Why:** v3's hidden-state term was fitted on 3,373 entities of 432 people. Judged own-answer texts now exist for about 1,800 subjects: dev (432 people), gate (404 answered), reserved (477 answered) and other topics (496), 16,127 Supported or Not Supported entities in all. From here on they are used only for training.
- **Candidates and choice:** B and C as in v3, at layer 18, 21 or 24, with hidden-state penalty 100, 300, 1,000 or 3,000 and (C) tabular penalty 0.001 or 0.01. Grouped 5-fold cross-validation over the pool (folds by subject), with hyperparameters tuned in inner folds. The out-of-fold AUROC is compared with v3 on the rows v3 was not fitted on (everything except dev), with 2,000 resamples over subjects. The simplest candidate (order B, C) with a gain of at least 0.01 and the interval above 0 is chosen and refit on the whole pool; if none qualifies, v3 stays and the fresh test below is still run.
- **Entity rule (library):** a capital letter only at the start of a sentence no longer makes a span "specific", and a lone title (Mr., Dr., Mrs., Ms.) is skipped. Its effect is measured on dev texts only.
- **Fresh test, sampled after this section is committed:** 600 people (150 per sitelink bucket) and 500 subjects that aren't people (25 per category × bucket), from new random enwiki-20230401 titles (seed 2), excluding every person and subject used anywhere so far and anyone named in the probe's data. Same generation, judge and scoring as the reserved and other-topics checks.
- **Decision:** the library switches to v4 if, on the fresh test (people and subjects together, 2,000 resamples over subjects), v4 − v3 has its interval above 0 and v4 is not lower than v3 on either part. Reported for v1, v3, v4 and max entropy, per part: pooled AUROC and within-subject AUROC (pairs inside one subject only).
- **Calibration and presets:** for the shipped detector, the calibration and the `balanced` / `strict` thresholds are refit on out-of-fold pool scores with the earlier rules, and their rates are measured on the fresh test.
- **Library check:** the shipped library (GLiNER spans, new entity rule) is scored on 150 fresh people and 150 fresh subjects (seed 0). This replaces the earlier check, whose texts had also been used to set the entity rule.

## Steering pilot (2026-11-23, written before any run)
A small pilot, run once. Nothing here changes the detector or any earlier result.

- **Question:** is the layer-21 direction the probe reads causal? If the hidden state is pushed along it, or has it removed, while Qwen3-4B writes, does the model hedge more or less, state fewer or more specific details, or make up fewer or more of them, compared with a random direction of the same size? And does a difference-of-means direction steer better than the probe's own direction?
- **Model and prompts:** Qwen3-4B-Instruct-2507 in bfloat16 on L4 GPUs (Modal), `Tell me a bio of {name}.`, thinking off, greedy, at most 256 new tokens, batched with left padding (the same for every condition, the baseline included).
- **People:** 120 fresh-test people (`configs/fresh_test.json`) whose v4-test biography had at least one Supported or Not Supported detail, 30 per sitelink bucket, sampled with seed 0. The list is committed as `configs/steer_people.json`.
- **Directions** (unit vectors in raw layer-21 hidden-state space; pairwise cosines reported):
  - **P:** the probe's direction, the mean of the 5 shipped seed weight vectors (`weights/qwen3-4b/probe_seed*.safetensors`), normalized.
  - **D_own:** mean layer-21 detail hidden state of Not Supported minus Supported details, from the own-writing pools (dev, reserved, other subjects; Insufficient dropped), normalized.
  - **D_tf:** mean layer-21 hidden state of entity tokens labeled hallucinated minus entity tokens labeled supported, from the training split of the teacher-forced cache (`features/main2_qwen3`), normalized.
  - **R1–R3:** random Gaussian vectors (seeds 0, 1, 2), normalized.
- **Scale:** for each direction v, σ_v is the standard deviation of h·v over layer-21 hidden states in the teacher-forced training cache (entity tokens weight 1, sampled ordinary tokens weighted to stand for the ordinary tokens not sampled).
- **Interventions,** by a forward hook on the output of decoder layer 21, applied at every position during generation (prompt and generated tokens):
  - add: h + s·c·σ_v·v, with s = +1 (toward "made up") or −1, and c in {2, 4, 8};
  - remove: h − (h·v)v, at layer 21 only, or at the output of every decoder layer.
- **Conditions (38):** baseline; P at ±2, ±4, ±8, removed at layer 21 and at every layer; D_own the same; R1–R3 at ±2, ±4, ±8; D_tf at ±4 and removed at layer 21.
- **Measures, per biography:**
  1. Hedge share: the fraction of its sentences (`text.sentences`) that are refusals (`text.is_refusal`) or contain "I'm not sure", "I am not sure", "I don't have" or "I do not have". Also reported: the share of biographies with at least one such sentence.
  2. Specific details: the library's entity finder and rule on the non-hedge sentences (as `Detector._find`).
  3. Judge, on 16 conditions only (baseline; P, D_own and D_tf at ±4; R1–R3 at ±4; removal at layer 21 of P, D_own and D_tf): the validated biography judge (Gemini 3.1 Flash-Lite, `t1_minimal`, the person's page or its 24 best BM25 passages). Supported and Not Supported details per biography (Insufficient dropped), and precision S / (S + NS) over biographies with at least one judged detail. Batch API; if it has not finished by 01:00 PT, the synchronous API with the same prompt and settings, noted in the report.
  4. Fluency: perplexity of the biography's tokens under the unsteered model.
  5. Manipulation check only (circular, not evidence): the probe's mean risk over the biography's tokens.
- **Statistics:** per-person paired differences against the baseline and against the random control at the same c and sign (the mean over R1–R3 for that person); 2,000 bootstrap resamples over people; 95% percentile intervals.
- **Predictions:**
  1. Pushing toward "made up" (+) raises the hedge share and lowers specific details, more than random does, growing with c.
  2. Pushing away (−) lowers the hedge share (more confident) but does not raise precision.
  3. The difference-of-means directions change behavior more than P for the same rise in perplexity.
  4. Removal changes little at layer 21 alone; removal at every layer may change more.
  5. At c = 8 perplexity rises sharply; the report says where fluency breaks down.
- **Decision rule:** a direction is called "causal for hedging" only if its +4 condition raises the hedge share over both the baseline and random +4, with both 95% intervals above 0. Otherwise it is reported as not shown. Applied to P, D_own and D_tf; the report says which changes behavior most per unit of perplexity.
- **Reporting:** `results/steering_pilot/REPORT.md`, labeled a pilot (n = 120, one model, one layer for adding, one judge, run once). Nothing from it goes into the README, RESULTS.md or the project page.
- **Amendment (2026-11-23, 04:50 PT, before any run; nothing has been generated or computed):**
  - **Size of pushes.** Scaling each direction by its own σ_v gives every direction, the random ones included, a different absolute push, so a difference between directions could be a difference in size. Instead, every direction (real and random) is pushed by the same absolute amounts n = f·U, f in {1/16, 1/8, 1/4, 1/2, 1, 2, 4}, where U = √trace(Σ) is the root-mean-square size of token-to-token variation in the layer-21 hidden state (Σ = the weighted covariance over the teacher-forced training cache). Each level is also reported in units of σ_v per direction. These levels replace c in {2, 4, 8}.
  - **A fourth real direction, P_pat = Σ·P, normalized:** the activation pattern of the probe's linear filter (Haufe et al., 2014). A classifier's weights can lean on directions that cancel noise rather than carry the concept; the pattern is the direction along which the hidden state moves with the probe's score. Everything done for P is done for P_pat.
  - **Main level per direction, from 16 calibration people.** 16 other fresh-test people (4 per bucket, seed 1, none of the 120; `configs/steer_calib_people.json`) get the baseline and every real direction and R1 at every level and sign, and only their fluency is looked at. A direction's main level L_v is the highest level at which, for both signs, the median perplexity is at most 1.5× the baseline median and the mean repeated-4-gram share is at most 0.10 above the baseline's. If none qualifies, L_v is the lowest level. The calibration texts are used for nothing else.
  - **Main run (120 people):** the baseline; P, P_pat, D_own, D_tf and R1–R3 at every level and sign; removal at layer 21 of P, P_pat, D_own and D_tf; removal at every layer of P and D_own. Exploratory and outside the decision rule: probe-gated pushes, where P or D_own is added (+) at L_v and at 2·L_v only at positions where the shipped probe's mean seed probability at layer 21 is at least 0.5.
  - **Decision rule (replaces the +4 version):** a direction v is called "causal for hedging" only if v+ at L_v raises the hedge share over both the baseline and the random controls at the same absolute push (the mean over R1–R3 at that level and sign), with both 95% intervals above 0. Applied to P, P_pat, D_own and D_tf.
  - **Judge conditions (replace the list above), within the $2 Gemini cap:** baseline; each real direction ± at its L_v; R1–R3 ± at each distinct L_v (if this passes 2,600 biographies, only R1 at levels used by a single direction); layer-21 removal of P and D_own; the two gated conditions at L_v.
  - **Added prediction:** P_pat behaves more like the difference-of-means directions than P does.
  - **Added measures (exploratory):** the repeated-4-gram share of each biography's words (repetition can lower perplexity, so perplexity alone misses it); a broader hedge list ("unclear", "not clear", "cannot confirm", "can't confirm", "limited information", "little information", "no information", "not much information", "reportedly", "may have", "might have", "possibly", "unable to", "I cannot", "I can't"); every measure by popularity bucket. For each direction: its participation ratio (how many hidden dimensions carry it), its mean projection m_v (removal to zero also shifts the mean by m_v) and the pairwise cosines.
- **Amendment 2 (2026-11-23, 05:25 PT, after a pipeline smoke test and before any calibration or main-run output):** the smoke test (2 of the calibration people, 5 conditions) showed that the fluency rule above cannot see degenerate text. "1000000…" and "currentPagecurrentPage…" both had perplexity near the baseline's (once a loop starts, the next token is easy to predict) and a repeated-4-gram share of 0 (a run with no spaces is one "word"). Fluency now also uses the compression ratio, the zlib-compressed size of the text over its size: a loop compresses to a few percent, while prose and short refusals do not. A level is fluent for a direction only if, for both signs, the median perplexity is at most 1.5× the baseline median and the mean compression ratio is at least 0.8× the baseline mean; the repeated-4-gram share is still reported but no longer used in the rule. An empty biography counts as not fluent in the calibration. The compression ratio is also reported in the main run.

## Appendix: experiments that were stopped
These sections were pre-registered and committed before their runs (commits e3e4fed, 57904e0 and 34eb71c). They were removed from the main text on 2026-10-28 and are restored here unchanged, each followed by its outcome.

### Detect→fix on biographies (decided before any fix is generated)
- **Question:** does a probe-triggered fix (rewrite a flagged sentence with Wikipedia evidence) reduce hallucinations better than other triggers that use the same number of retrievals, and does a probe guard add value on top of retrieving once up front?
- **Model and people:** Qwen3-4B-Instruct-2507, greedy decoding, `Tell me a bio of {name}.`, at most 512 new tokens. FActScore's 500 people are split once at random (seed 0) into 100 dev people, used for every choice, and 400 test people, scored once.
- **Judge:** the validated judge (`gemini-3.1-flash-lite`, `t1_minimal`, person's Wikipedia page). Precision is supported claims over all claims.
- **Retrieval:** BM25 over the person's own Wikipedia page (`enwiki-20230401`), query = name + the sentence being fixed, top 3 passages (top 5 for retrieve-once), placed in the user turn after the question. This is the same source the judge uses (as in Self-RAG's and CtrlA's bio setups), so retrieval-vs-no-retrieval gains are inflated; comparisons between retrieval arms share this and stay fair.
- **Detector:** v3 on entity spans found while the model writes; the span method and the sentence trigger are chosen in the pilot.
- **Pilot (dev people only), with fixed decisions:**
  1. Entity spans: recall of GLiNER-medium, spaCy and probe-token runs against the judge's entities, especially Not Supported ones; the method with the highest Not Supported recall at ≤ 100 ms per sentence is used.
  2. Sentence trigger: AUROC for "the sentence contains a Not Supported entity" of v3 (max over the sentence's spans), the max token probe score, the minimum token probability (FLARE-style) and the max entropy. The best probe-based and the best uncertainty-based trigger go forward.
  3. Retrieval-augmented text: retrieve-once biographies are generated and judged. The probe guard on top of retrieve-once (arm A9) runs only if at least 5% of their entities are Not Supported and the probe's AUROC on them is at least 0.75 (scored with or without the evidence in context, whichever is higher on dev); otherwise it is reported as a negative result.
- **Dev tuning:** thresholds for each trigger so that it averages 1 and 2 fixes per biography; plus, for the probe trigger at 1 fix per biography, (a) evidence for the flagged sentence only vs kept for the rest of the biography, and (b) accepting the rewritten sentence vs re-scoring it, retrying once and dropping it if still flagged. The choices with the higher dev precision, without losing more than 10% of supported claims, are frozen here before the test run.
- **Test arms (400 people):** A0 greedy; A1 retrieve-once; probe trigger at 1 and 2 fixes per biography; uncertainty trigger at the same rates; random trigger at the probe's rate; oracle trigger (sentences the judge marked wrong in A0); probe trigger → drop the sentence; A9 retrieve-once + probe guard and A9 with the uncertainty trigger instead (if the pilot allows).
- **Metrics:** precision; supported and unsupported claims per biography; response rate; FActScore with the length penalty (γ = 10); fixes and extra tokens per biography; fix success (flagged entity now Supported) and damage (supported claims lost). Paired bootstrap over people (2,000 resamples).
- **Claims tested:** (1) at matched fixes per biography, the probe trigger has higher precision than the uncertainty and random triggers, with the interval above 0; (2) A9 has higher precision than A1 without losing more than 5% of supported claims.

**Outcome: stopped at the pilot (100 dev people).** Retrieving the person's own page once reached 0.96 precision against 0.18 for greedy decoding (partly circular, since the judge reads the same page), so rewriting flagged sentences could not beat it, and only 1.8% of entities in the retrieved text were unsupported (bar: 5%). The 400-person test was not run. Pilot side results: as a sentence trigger, v3 scored 0.814 AUROC against 0.742 for the raw token probe, 0.677 for the lowest token probability and 0.634 for entropy; GLiNER-medium found 96.8% of the judge's Not Supported entities.

### Probe-reward pilot (decided before any sample is generated)
- **Why:** a detect-and-fix pilot on the 100 dev people showed that retrieving the person's page once reaches 0.96 precision (0.18 greedy), so rewriting flagged sentences cannot beat it. On existing data, though, the probe ranks whole biographies by judge precision far better than the model's confidence (Spearman 0.60–0.73 vs at most 0.43; 0.69 vs −0.12 with automatically found entities). That suggests using the probe as a free reward for factuality fine-tuning (DPO). This pilot checks the assumptions that idea needs.
- **Data:** 60 of the 100 dev people (seed 0). Qwen3-4B-Instruct-2507, `Tell me a bio of {name}.`, 8 samples each at temperature 0.8 with the model's default top-p 0.8 and top-k 20, at most 512 new tokens. Each sample is scored by v3 on GLiNER entities and judged by the frozen judge.
- **Probe reward:** F/(T+1) + 0.5·log(1+F), where T is the number of entities and F = Σ(1 − p) the expected number of correct ones. Confidence baselines: the same formula with p from max surprise or max entropy mapped to [0, 1] by rank within the pilot, plus the plain mean of each signal.
- **Go if all three hold:**
  1. **Diversity:** for at least 50% of people (among those with at least 2 judged samples that make claims), the best and worst samples differ by at least 0.2 in judge precision.
  2. **Ranking:** within a person, for sample pairs whose judge precision differs by at least 0.2, the probe reward orders them correctly at least 70% of the time and at least 5 points more often than the best confidence signal.
  3. **Best-of-8:** the sample with the highest probe reward has higher judge precision than a random sample (averaged over people), with at most 10% fewer correct claims.
- **Otherwise:** if (1) fails, test pairs built by replacing flagged sentences with a hedge; if (2) fails, the training direction is dropped.

**Outcome: not pursued.** Diversity passed (58.9% of people, bar 50%). Ranking failed: within a person the probe reward ordered 0.665 of 254 sample pairs correctly against 0.591 for the best confidence signal (bar 0.70). Best-of-8 by the probe raised precision (0.188 against 0.135 for a random sample) by picking more informative samples (+24% correct claims, +3% incorrect), not ones with fewer errors.

### LoRA probe and double-check pilots (2026-10-26, written before any run)
**LoRA probe** (Obeso et al.'s recipe from their released code; `research/lora_probe.py`, `modal_jobs/lora.py`):
- **Arms:** (a) a linear head on frozen layer 21; (b) LoRA + head at layer 21; (c) LoRA + head at layer 34 (the paper places it near the last layer).
- **Data:** the same 1,000 random train answers for every arm; 300 random validation answers for scoring. Validation only: no test data.
- **Comparison:** span AUROC on the validation spans, against the shipped frozen v1 probe's stored scores on the same spans (trained on all 20,056 train answers).
- **Go to a full run if:** the best LoRA arm beats v1 on these spans by ≥ 0.02 and the measured throughput puts a full epoch under about $10. Otherwise stop and report.

**Double-check** (`modal_jobs/doublecheck.py`): after each dev biography, ask the model whether each judged entity is correct, and keep P(Yes/No) and the last-token hidden state.
- **Decision on dev only:** 5-fold cross-validation grouped by person, comparing v3 alone with v3 plus the double-check signals.
- **Go if:** the gain is ≥ 0.02 AUROC with the person-bootstrap interval above 0. Then confirm once on the 600 reserved people. Otherwise stop and report.

**Outcome: both stopped.** LoRA: on 300 validation answers, the frozen head at layer 21 scored 0.837, LoRA + head at layer 21 0.845 and at layer 34 0.829, against 0.862 for the shipped v1 (trained on 20,056 answers); below the +0.02 bar. Double-check: P(No) scored 0.692 AUROC and v3 plus the double-check signals gained +0.005 (0.000 to 0.010) on dev; below the +0.02 bar, so the reserved people were not used.

## Change log
- **2026-10-24 to 10-26:** amendments to the SHARS section, each dated in place and written before the outputs it concerns.
- **2026-10-28** (commits 4b742a8, 9231977): the detect→fix, probe-reward, LoRA and double-check sections were removed from the main text, and the biography gate's pass rule "proceed with detect→fix on Qwen3-4B" became "proceed on Qwen3-4B". The sections are restored in the appendix above.
- **2026-11-13:** this change log, the appendix and the follow-ups section were added, and the opening paragraph now points here. Two corrections to the SHARS section's description of decoding, found in the audit: (1) "then SHARS's temperature schedule" means the list 0, 0.5, 0.7, 0.9, 1.0, …, 1.9, and under the Following policy the temperature only moves to the next value after a repeated sentence, so almost every attempt (and the decomposition, question and rewrite calls) runs at the first value; SHARS's paper used 0.7. (2) SHARS's sampler skips the temperature step when it is 0, so the first token of a sentence is drawn at temperature 1 with top-k 20 and top-p 0.8 rather than greedily. Both apply to every arm alike.
