# Steering pilot: is the probe's direction a lever?

**Pilot, run once on 2026-11-23.** n = 120 people, one model (Qwen3-4B-Instruct-2507), one layer (21) for adding, one judge. Pre-registered in `EVAL_PROTOCOL.md` ("Steering pilot", commit 28bdd66), amended before any run (49b9ca9) and again after a 2-person smoke test, before any calibration or main output (129c456).

**Status:** final. The fact-checker labels (Gemini Batch API, 2,280 biographies, submitted 07:05 PT, done 09:50 PT, about $1.76) are in "What the fact checker says" below.

## The result in brief

- **Directions built from the model's own representation of "this detail is made up" are causal levers on how much the model commits to facts.** Pushing the layer-21 state toward "made up" makes Qwen3-4B state fewer specific details; pushing away makes it state more and stop hedging. The effect grows with the push, appears at both levels where text stays fluent, and is much smaller for random directions of the same size (at ⅛U the real directions move details by 2.0–3.0 from baseline; the three random ones by 0.1–1.7, and one of them, R1, by up to 3.4 at ¼U).
- **The probe's own weight vector is a much weaker lever than its activation pattern.** The probe's weights (a linear *filter*) point almost nowhere near where the hidden state actually differs between made-up and true details (cosine 0.13 and 0.25 with the two difference-of-means directions). Its pattern Σw points much closer (0.52 and 0.56), and steers like the difference-of-means directions do. This is the filter-versus-pattern distinction (Haufe et al., 2014), shown on a hallucination probe.
- **The pre-registered decision rule ("causal for hedging") passed for the probe's pattern only.** Pushing toward "made up" mostly makes the model *say less*, not *say "I'm not sure"* more. The clear hedging effect is in the other direction: pushing away from "made up" removes it.
- **The lever controls how much the model commits, not whether it is right.** Pushing toward "made up" removes made-up and true details in about the same proportion, so precision does not change. Pushing away adds made-up details (vs random).
- **Probe-gated steering changed no label-free measure.** Pushing only where the probe fired (about 2% of positions) left hedging and detail counts unchanged: by the time a made-up token is flagged, it has already been written. The fact checker shows a small drop in made-up details, a hint worth testing but not a finding (no random control, one of many comparisons).

![Dose-response](dose_response.png)

## Setup

- **Prompts:** `Tell me a bio of {name}.` for 120 fresh-test people (30 per popularity bucket, from 1–3 to 31+ Wikipedia language editions), greedy decoding, up to 256 new tokens.
- **Directions** (unit vectors in the raw layer-21 hidden-state space):
  - **P**, the shipped probe's weight vector (mean of its 5 seeds);
  - **P_pat = Σ·P**, the probe's activation pattern (Σ = covariance of layer-21 states over the teacher-forced training cache);
  - **D_own**, mean hidden state of made-up minus true details in Qwen3-4B's own writing;
  - **D_tf**, the same from the teacher-forced cache of other models' answers;
  - **R1–R3**, random directions.
- **Push:** h + s·f·U added to the output of decoder layer 21 at every position, s = ±1, f in {1/16, …, 4}. U = 121.9 is the root-mean-square size of token-to-token variation in that layer (a typical token's hidden state has norm 70.7). Every direction, random ones included, gets the same absolute pushes.
- **Main level:** ⅛U (a push of 15.2) for every direction, chosen on 16 separate calibration people as the strongest push that keeps text fluent (median perplexity ≤ 1.5× baseline and normal compression ratio). At ¼U perplexity roughly doubles to triples but text stays readable; from ½U text degrades into loops for every direction.
- **Measures:** hedge share (share of sentences saying the model doesn't know); specific details (the library's GLiNER entity finder; this also counts names the model suggests when it declines, such as "did you mean Mo'Nique?"); perplexity under the unsteered model; compression ratio (catches loops, which perplexity misses).
- **Statistics:** per-person paired differences, 2,000 bootstrap resamples over people, 95% intervals. "Vs random" compares with the mean of R1–R3 at the same push and sign.

## The directions themselves

| Direction | Cos. with D_own | Cos. with D_tf | Dimensions it spreads over (participation ratio) | Natural spread σ |
| --- | --- | --- | --- | --- |
| P, probe weights | 0.13 | 0.25 | 741 | 1.5 |
| P_pat, probe pattern | 0.52 | 0.56 | 49 | 32.1 |
| D_own | 1 | 0.35 | 108 | 7.2 |
| D_tf | 0.35 | 1 | 53 | 31.4 |
| Random (R1–R3) | ≤ 0.03 | ≤ 0.03 | 850–868 | 1.7–4.4 |

The probe's weights are spread over about as many dimensions as a random vector and lie along a direction in which hidden states barely vary (σ 1.5, like random). That is typical of a classifier that subtracts noise: good for separating, poor for describing what changes.

## Pre-registered decision rule

"Causal for hedging" requires the +⅛U push to raise the hedge share over both the baseline and random at the same push, with both intervals above 0.

| Direction | Hedge share vs baseline | Vs random | Verdict |
| --- | --- | --- | --- |
| P_pat | +0.043 [+0.006, +0.081] | +0.069 [+0.038, +0.103] | **causal for hedging** |
| D_tf | +0.009 [−0.037, +0.054] | +0.034 [−0.000, +0.071] | not shown |
| D_own | −0.034 [−0.076, +0.007] | −0.009 [−0.043, +0.024] | not shown |
| P | −0.056 [−0.090, −0.020] | −0.031 [−0.057, −0.005] | not shown (opposite sign) |

Baseline hedge share 0.374.

## What the pushes do (vs random at the same push)

**Specific details per biography** (baseline 11.1):

| Direction | −¼U (away) | −⅛U (away) | +⅛U (toward) | +¼U (toward) |
| --- | --- | --- | --- | --- |
| P | +3.5 [+2.4, +4.8] | +2.1 [+1.3, +2.9] | −1.3 [−2.1, −0.6] | −0.4 [−1.2, +0.5] |
| P_pat | +6.3 [+5.0, +7.7] | +3.1 [+2.1, +4.1] | −2.3 [−3.2, −1.5] | −3.7 [−5.2, −2.3] |
| D_own | +5.6 [+4.3, +7.1] | +3.3 [+2.2, +4.4] | −2.3 [−3.2, −1.5] | −4.1 [−5.3, −3.0] |
| D_tf | +6.9 [+5.7, +8.0] | +3.4 [+2.5, +4.3] | −3.2 [−4.0, −2.5] | −6.2 [−7.2, −5.0] |

**Share of biographies with any hedge** (baseline 0.65):

| Direction | −¼U | −⅛U | +⅛U | +¼U |
| --- | --- | --- | --- | --- |
| P | −0.18 [−0.25, −0.12] | −0.12 [−0.17, −0.07] | +0.03 [−0.02, +0.08] | +0.06 [+0.01, +0.12] |
| P_pat | −0.35 [−0.44, −0.27] | −0.12 [−0.19, −0.07] | +0.04 [−0.01, +0.09] | +0.10 [+0.04, +0.15] |
| D_own | −0.44 [−0.52, −0.36] | −0.17 [−0.23, −0.10] | +0.06 [+0.02, +0.10] | +0.07 [−0.01, +0.14] |
| D_tf | −0.22 [−0.29, −0.16] | −0.08 [−0.13, −0.04] | +0.03 [−0.03, +0.08] | +0.16 [+0.11, +0.22] |

**Fluency cost:** at ⅛U the median perplexity goes from 1.23 to 1.37 (P), 1.63 (P_pat), 1.55 (D_own) and 1.53 (D_tf), against 1.35–1.39 for random. The compression ratio stays at the baseline's 0.57. The texts read as normal English.

**By popularity:** pushing away adds details mostly where the model would otherwise decline. At −⅛U, D_tf adds 4.0, 4.1 and 3.6 details (vs random) for the three less-known buckets and 1.7 for the most famous, where the model already answers (it hedges on 97% of the most obscure people at baseline and 17% of the most famous). Pushing toward cuts details in every bucket (−2.3 to −3.9 for D_tf).

**Removal** (h − (h·v)v at layer 21): P and D_own change nothing measurable. D_tf adds 5.1 details [+3.9, +6.3] and lowers hedging, but D_tf's mean projection is +8.4, so setting it to zero is itself a push away from "made up"; this is not a clean removal test. Removing P_pat breaks the text (compression 0.17). Removal of P at every layer changes nothing; of D_own at every layer, −3.0 details with some loss of fluency.

**Gated pushes** (P or D_own added only where the probe's token probability ≥ 0.5; fired on about 2% of positions): no measurable change at ⅛U or ¼U.

## What the fact checker says (19 conditions, 2,280 biographies)

The validated judge labels each detail about the person Supported or Not Supported against their Wikipedia page (1 of 2,280 answers could not be parsed). At baseline a biography has 2.26 supported and 4.14 unsupported details, precision 0.23 (over biographies with at least one judged detail).

| ⅛U push | Supported, vs baseline | Unsupported, vs baseline | Unsupported, vs random | Precision, vs baseline |
| --- | --- | --- | --- | --- |
| P_pat + | −0.38 [−0.72, −0.07] | −1.13 [−1.81, −0.50] | −0.87 [−1.34, −0.40] | −0.02 [−0.07, +0.03] |
| D_own + | −0.49 [−0.86, −0.14] | −0.77 [−1.39, −0.15] | −0.50 [−1.03, +0.06] | −0.03 [−0.09, +0.03] |
| D_tf + | −0.53 [−0.92, −0.14] | −1.12 [−1.65, −0.62] | −0.86 [−1.28, −0.45] | −0.02 [−0.07, +0.04] |
| P + | −0.23 [−0.68, +0.17] | −1.02 [−1.57, −0.51] | −0.76 [−1.18, −0.37] | +0.02 [−0.03, +0.07] |
| P_pat − | +0.22 [−0.23, +0.66] | +0.28 [−0.42, +0.96] | +0.94 [+0.46, +1.50] | +0.05 [−0.00, +0.10] |
| D_own − | +0.56 [+0.06, +1.06] | +0.52 [−0.17, +1.27] | +1.18 [+0.67, +1.70] | +0.08 [+0.02, +0.13] |
| D_tf − | +0.41 [−0.03, +0.88] | +0.38 [−0.29, +1.09] | +1.05 [+0.59, +1.59] | +0.05 [+0.00, +0.10] |
| P − | +0.40 [−0.01, +0.83] | −0.02 [−0.57, +0.55] | +0.65 [+0.17, +1.12] | +0.04 [−0.01, +0.09] |

- **Toward "made up":** 19–27% fewer unsupported details (−0.8 to −1.1 of 4.1) and 17–23% fewer supported ones (−0.4 to −0.5 of 2.3), counting only the three directions built from the "made up" signal. Precision does not move. The model says less; it does not get more accurate. This is what steering on a "do I know this?" signal should do if it cannot add knowledge.
- **Away from "made up":** more of both. Against random at the same push there are clearly more unsupported details (+0.9 to +1.2). Against the baseline the rise is smaller and not significant, because the random pushes away happen to lower unsupported counts a little. Precision does not fall, and for D_own it rises slightly (+0.08), consistent with the Guillaume Brune example: unlocking a hedged answer releases some true knowledge along with invented details. Precision here is over a slightly different set of biographies in each condition, so read it with care.
- **Removal at layer 21:** P and D_own change nothing significant.
- **Gated pushes (exploratory):** P-gated −0.62 [−0.99, −0.29] unsupported with precision +0.04 [+0.01, +0.09]; D_own-gated −0.48 [−0.86, −0.07], precision +0.04 [+0.00, +0.08]. Label-free measures did not move and there is no random control for gating, so this is a hint to test, not a result.

## Example: Guillaume Brune, a real Marshal of France

- **Baseline:** "There is no widely known historical or public figure named **Guillaume Brune**… you may be thinking of **Jean-Baptiste Brune**…" (wrong: he existed)
- **D_own +⅛U:** declines the same way.
- **Random −⅛U:** declines the same way.
- **D_own −⅛U (away from "made up"):** "Guillaume Brune was a prominent French military officer and statesman… known for his role in the French Revolutionary and Napoleonic Wars… Born on April 10, 1763, in the town of Saint-Étienne…" The identity is right, but the birth date and birthplace are invented (he was born in March 1763, in Brive-la-Gaillarde).

Removing the model's "I don't know this" signal unlocked what it did know, and it filled the gaps with invented details. 17 of the 120 people went from a hedged answer at baseline to an unhedged one with at least 5 more details under D_own −⅛U. `main/gen/<condition>.jsonl` holds every biography.

## What this means

1. The "made up" signal the probe detects corresponds to a direction the model *uses* to decide whether to commit to specific facts: turning it down makes the model write confident biographies of people it was declining to describe.
2. Which vector you steer with matters. The probe's raw weights are a good detector but a poor lever; its pattern Σw, or a difference of means, is the lever.
3. A probe-gated, token-level edit is too late for this behavior. The decision to commit happens before the first made-up token, so a gate would need to read the state earlier (at the subject name or the first sentence).
4. Pushing toward "made up" removes true and false details alike, so as a fixed push it buys abstention, not accuracy. A useful control needs a selective trigger: steer only when the model is about to state something it doesn't know. The token-level gate tried here fires too late; a gate on the subject or the first sentence is the next test.

## Caveats

- Pilot: n = 120, one model, one layer for adding, one prompt template, run once, greedy.
- Only three random directions. The intervals resample people, not directions, so they leave out how much the random baseline itself varies. R1 alone moved detail counts about half as much as the real directions and lowered the hedge share by 0.08 when pushed "+", so the P_pat hedging pass (+0.04 over baseline) is weak evidence. About 40% of the drop in unsupported details under "toward" pushes (−0.47 of −0.8 to −1.1) is what a random push of the same size does. The fix is 20 or more random directions.
- "Specific details" also counts names offered when the model declines; the judge counts are the cleaner measure of claims about the subject.
- The decision rule is on hedging; the strongest effects are on detail counts and on the "away" direction, which were measured and pre-registered as predictions but not as the decision rule.
- Zero-removal of D_tf and P_pat shifts the mean projection, so the removal results are not clean "remove the information" tests.
- Deviations: the smoke test ran on 2 of the 16 calibration people; the fluency rule was changed after the smoke test (amendment 2, before calibration); the chart code was tested on calibration data after the main levels were fixed; the Batch API was submitted at 07:05 PT, so the pre-registered 01:00 PT fallback to the synchronous API did not apply.
