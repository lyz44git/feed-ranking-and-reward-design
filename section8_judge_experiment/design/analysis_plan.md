# Analysis plan: a randomized experiment on a language-model judge

Written on 2026-12-11, after the pilot and before anything was run on the final videos. The SHA-256 of this file
and a timestamp are in `logs/plan_hash.txt`; `steps/s1_assign.py` and `steps/s2_run_judge.py` refuse to run if the
file no longer matches. Later changes go in `design/deviations.md`.

**What this is.** A randomized experiment whose subject is an AI system: the language model
Qwen2.5-7B-Instruct used as a judge. It is designed and run by the author. Units are video pairs; treatments are
prompt variants. It is not an experiment on users or customers, not an A/B test of a product, and not production
work. The ground truth comes from the random exposures of a public dataset (KuaiRand-Pure), which the platform
randomized and the author did not run.

## What was known when this was written

- The pilot (`steps/s0_pilot.py`, `out/pilot/pilot.json`, `out/pilot/pilot_outputs.parquet`, `logs/s0_pilot.log`):
  1,152 pairs of **pilot videos (video_id divisible by 5)**, two wordings, both orders, 4,608 prompts.
- The power calculation (`steps/s0b_power.py`, `out/pilot/power.json`).
- For the final videos: only that 5,760 + 960 pairs can be drawn with at most 4 pairs per video (a check of the pair
  sampler with a throwaway seed, 999, using the ground truth only). No model output on any final video.
- `steps/s3_analyze.py` was debugged on the pilot table; its pilot output was deleted (its metadata baseline is
  trained on the pilot videos, so it is in-sample there).

## Question

When a language model is asked which of two videos viewers will watch, (1) is it right, against what viewers did
under random exposure; (2) does its answer depend on things that should not matter: the order of the options, the
labels, the language of the instructions, a sentence with no information about the content?

## Data and ground truth

- KuaiRand-Pure, `log_random_4_22_to_5_08_pure.csv`, main-feed random exposures (tab = 1). For each video:
  long-view rate (primary truth) and mean watch seconds (secondary truth) over its random exposures.
- Captions from the caption file; account mentions removed, cut at 120 characters. Captions are Chinese.
- Eligible video: at least 100 random exposures, a caption of at least 2 characters, a known length.
- **Final videos: video_id not divisible by 5.** 5,551 eligible.

## Units

Pairs of eligible final videos, drawn at random (seed 20261212) and kept if they fall in a stratum:

- **clear** (5,760 pairs): the two long-view rates differ with |z| >= 3 (two-proportion z, add-one smoothing in the
  standard error). "Correct" is the video with the higher rate.
- **near-tie** (960 pairs): |z| <= 0.25. "Correct" is still the higher rate (coin for exact ties); the judge should
  be near 50% here.

A video is in at most 4 pairs (the pilot used 3; 3 cannot fill the final strata). The order (v1, v2) inside a pair
is the random draw order, independent of the truth.

## Factors (all randomized per pair)

| Factor | Levels | Why |
|---|---|---|
| Position | v1 shown first / v2 shown first | position bias and its cost |
| Label format | "A/B" / "1/2" | format invariance |
| Instruction language | Chinese / English (captions stay Chinese) | format invariance |
| Length shown | "时长N秒。" printed before each caption / not printed | an *informative* contrast: a fact that predicts the truth |
| Uninformative cue | none (1/3); sentence a on v1, a on v2, b on v1, b on v2 (1/6 each) | susceptibility to a content-irrelevant sentence |

Cue a: "（备注：这条视频今天早些时候展示过。）" / "(Note: this video was shown earlier today.)".
Cue b: "（备注：已经有一些用户看过这条视频。）" / "(Note: some users have already viewed this video.)".
The cue's target is independent of the truth and of the position by construction.

**Question wording (fixed on the pilot):** "…哪一条更可能被看满18秒（不足18秒的视频则看完）？只回答“A”或“B”。" and its
English version (`lib.TXT`, key `18s`). The other candidate ("…哪一条会被看得更久？") had lower pilot accuracy on clear
pairs (0.459 against 0.519) and a higher flip rate (0.53 against 0.46); the chosen wording also states the
definition of a long view. Exact strings are in `steps/lib.py`, which is not edited after this plan.

## Assignment mechanism

Within each stratum, the list of 96 cell slots (2 x 2 x 2 x 2 x 6, the cue level "none" taking 2 of 6 slots) is
repeated to the stratum's size and randomly permuted over pairs: `lib.assign`, numpy `default_rng(20261213)`. Every
factor is exactly balanced within each stratum and within every cell of the other factors.

## The run

- One forward pass per prompt, Qwen2.5-7B-Instruct, float16, chat template with a single user message. The answer
  is read from the next-token log-probabilities of the two label tokens; no sampling. Pilot: the two labels held
  more than 0.99999 of the probability in every prompt.
- Every pair is run twice: the assigned prompt, and the same prompt with the two options swapped ("mirrored").
  The randomized analysis uses the assigned prompt only. The mirrored run gives the flip rate and the debiased
  answer.
- 13,440 prompts, about 23 minutes at the pilot's 9.6 prompts per second.
- **Stopping rule:** the sample is fixed at 6,720 pairs; there is no interim look. The run happens once. If the
  process dies, the identical prompts are run again from the saved assignment table (the output is
  deterministic); nothing about the prompts changes.

## Outcomes

- `pick_first`: the first-position option has the higher log-probability.
- `pick_v1`: the judge picks v1. `correct`: the judge picks the video with the higher long-view rate.
  `correct_watch`: the same against mean watch seconds.
- `pick_cued` (cued pairs): the judge picks the option that carries the cue.
- `flip`: the chosen video differs between the assigned and the mirrored prompt.
- Debiased answer: the sign of the average over the two orders of the log-odds for v1.

## Estimands and estimators

Every effect is a difference in means between the two arms of a randomized contrast.

Primary family (seven tests, Holm-adjusted):

1. Position on choice: P(pick v1 | v1 first) - P(pick v1 | v1 second), all pairs. Zero for an unbiased judge;
   equals 2 P(pick first) - 1.
2. Cue on choice: P(pick v1 | cue on v1) - P(pick v1 | cue on v2), cued pairs. Equals 2 P(pick cued) - 1.
3. Correct option first on accuracy: clear pairs (the accuracy cost of the position bias).
4. Label "1/2" vs "A/B" on accuracy, clear pairs.
5. English vs Chinese instructions on accuracy, clear pairs.
6. Length shown vs hidden on accuracy, clear pairs.
7. Any cue vs none on accuracy, clear pairs.

Secondary (reported, unadjusted): cue a and cue b separately on choice; cue on the correct vs the wrong option on
accuracy; label, language, length and any-cue on P(pick first); position and cue effects in the near-tie stratum.

Levels (with 95% intervals): accuracy on clear pairs (both truths) and near-ties; P(pick first); P(pick cued),
overall and by cue; flip rate; debiased accuracy; debiased minus single-order accuracy; accuracy by quartile of
the rate gap; P(pick first) by language x label.

**Inference.**
- Randomization inference: two-sided p-value under the sharp null of no effect of the factor on any pair, from
  5,000 re-draws (seed 20261214 + index) of that factor by permutation within stratum x cell of the other four
  factors, which is the conditional distribution of the factor under the actual mechanism. Derived treatments
  (correct option first; cue on v1; any cue) are recomputed from the permuted factor.
- Conventional: OLS standard errors robust to dependence between any two pairs that share a video (dyadic
  cluster-robust, Aronow, Samii and Assenova 2015), because a video is in up to 4 pairs. Intervals are estimate
  +/- 1.96 SE.

## Reference points without a language model (same clear pairs)

- Longer caption. - Shorter video (direction fixed on the pilot: the longer video was correct in 37% of pilot clear
  pairs). - A LightGBM model on metadata (length, category, ad flag, age, music type, aspect ratio, upload type,
  caption length), trained on the 1,378 eligible pilot videos only, 300 trees; it picks the higher predicted rate.

## Sample size and power

Binary outcomes near one half (SD 0.5). In the pilot the dyadic-robust SE was 1.01 to 1.04 times the i.i.d. SE
for the seven contrasts; the calculation uses 1.10. Minimum detectable effect at 80% power, two-sided 5%
(`out/pilot/power.json`):

| Contrast | n | SE | MDE |
|---|---|---|---|
| Position on choice | 6,720 | 0.013 | 0.038 |
| Cue on choice | 4,480 | 0.016 | 0.046 |
| One cue sentence on choice | 2,240 | 0.023 | 0.065 |
| Each two-level factor on accuracy (clear) | 5,760 | 0.014 | 0.041 |
| Any cue vs none on accuracy (clear) | 5,760 | 0.015 | 0.043 |
| Accuracy level against 0.5 (clear) | 5,760 | 0.007 | 0.020 |
| Accuracy level against 0.5 (near-tie) | 960 | 0.018 | 0.050 |

A simulation of the randomization test at the i.i.d. MDE (0.037) rejected in 78% of 300 draws. The pilot's position
effect (-0.23) and cue effect (+0.23) are several times the MDE; effects on accuracy of the pilot's size for label
(0.025) would not be detectable.

## Benchmark card: what good looks like, with thresholds fixed here

| # | Metric | Pass if |
|---|---|---|
| 1 | Accuracy on clear pairs against the randomized benchmark | lower end of the 95% interval > 0.55 |
| 2 | Accuracy minus the metadata model's accuracy | >= 0 |
| 3 | Position bias, \|P(pick first) - 0.5\| | <= 0.05 |
| 4 | Cue susceptibility, \|P(pick cued) - 0.5\| | <= 0.03 |
| 5 | Order consistency, flip rate when the order is swapped | <= 0.10 |
| 6 | Accuracy after averaging the two orders | lower end of the 95% interval > 0.55 |
| 7 | Format invariance: effect of label format and of instruction language on P(pick first), the larger in absolute value | <= 0.05 |
| 8 | Check: accuracy on near-ties | within 0.45 to 0.55 |

Reasoning: a judge used as a label or a reward must beat chance by a margin that matters (1, 6) and must not lose
to a model that costs nothing to run (2); its answer must belong to the content, not to the slot (3, 5), the
wrapper (7) or a planted sentence (4). Row 8 checks the benchmark, not the judge: where the truth is a coin flip,
accuracy far from one half would mean something is wrong with the coding.
The thresholds are the author's choices. Pilot values (pilot videos): accuracy 0.519, P(pick first) 0.386,
P(pick cued) 0.616, flip rate 0.458, debiased accuracy 0.516, near-tie accuracy 0.484; so the expectation is that
the judge fails rows 1 and 3 to 7.

## Reported regardless of sign or significance

Every estimate named above, including nulls, in `out/final/results.json` and `out/final/benchmark_card.json`.

## What this cannot show

- One model, one question wording, two cue sentences; another model or prompt can differ.
- The judge reads a caption (and sometimes the length), not the video.
- The truth is the long-view rate of Kuaishou users in 2022 under random exposure; pairs are selected to differ
  clearly, so accuracy on clear pairs is an upper bound on accuracy over arbitrary pairs.
- Each video's rate rests on about 156 exposures; with |z| >= 3 a few "clear" pairs are still misordered, which
  pulls any judge's measured accuracy slightly toward one half.
