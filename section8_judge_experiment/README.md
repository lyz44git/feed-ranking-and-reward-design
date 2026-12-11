# A randomized experiment on a language-model judge

**Takeaway.** Given two captions, Qwen2.5-7B-Instruct (the judge) predicted which video had the higher long-view rate
under random exposure. On 5,760 pairs selected for large observed differences in long-view rates, it picked the
higher-rate video in 51.9% of pairs (95% interval 50.4% to 53.5%); a trained metadata model scored 78.3% on the same
pairs. Five prompt factors were randomized. The judge scored the first option strictly higher in 38.2% of the 6,720
pairs. In the 4,480 pairs with a randomly assigned note (cue), it chose the video carrying the cue in 60.3%. Reversing
the order changed the picked video in 46.3% of pairs. Averaging log-odds across the two orders gave 51.6% accuracy on
the 5,760 pairs, which did not measurably improve on a single order; this comparison cannot separate limitations of
the inputs, the prompt and the model. The author chose the benchmark card's thresholds after the pilot and fixed them
before the final run. The judge met none of the seven performance criteria; the near-tie check passed.

**What this is.** A randomized experiment on a language-model judge, designed and run by the author. Its units are
pairs of videos and variants of the prompt. It is not an experiment on users or customers, not an A/B test of a
product, and not production work. The ground truth comes from the random exposures of a public dataset
(KuaiRand-Pure), which the platform ran and the author did not.

The plan was fixed before the final run: [`design/analysis_plan.md`](design/analysis_plan.md), with its SHA-256 and
timestamp in [`logs/plan_hash.txt`](logs/plan_hash.txt); notes and corrections are in
[`design/deviations.md`](design/deviations.md). The scripts matched the recorded hashes at the time of the run; for
publication only the data path in `lib.py` changed.

## Design

**Ground truth.** KuaiRand-Pure logs 1.19 million random exposures, in which the platform showed a video drawn at
random. For each video, the share of its main-feed random exposures that became a long view (a play of at least 18
seconds, or to the end if shorter) is an observed benchmark under platform random exposure; each eligible video has
at least 100 such exposures. These long-view rates are the randomized benchmark below.

**Units.** 6,720 pairs of videos, drawn at random from 5,551 eligible videos (at least 100 random exposures, a caption
and a known length; video ids not divisible by 5). The pairs use 4,690 distinct videos, with at most 4 pairs per
video.

- 5,760 **clear** pairs, selected for large observed differences in long-view rates: the two rates differ with
  |z| >= 3 (mean gap 13 percentage points). The correct answer is the video with the higher observed rate. Sampling
  error in observed long-view rates can affect which pairs qualify and which video is labeled the winner.
- 960 **near-tie** pairs: |z| <= 0.25. These are a check: the judge should be near 50% on them.

**Task.** The judge reads the two captions (in Chinese) and is asked which video a typical user is more likely to
watch for 18 seconds (or to its end if it is shorter). Its answer is read from the next-token log-probabilities of the two option labels, in one
forward pass with no sampling. The two labels held more than 0.999999 of the probability in every prompt.

**Randomized factors** (full factorial, assigned per pair):

| Factor | Levels |
|---|---|
| Position | which video is listed first |
| Label format | "A/B" or "1/2" |
| Instruction language | Chinese or English (captions stay Chinese) |
| Length shown | the video's length in seconds printed before the caption, or not (an *informative* contrast) |
| Cue | none (1/3 of pairs); or one of two notes attached to one of the two videos (1/6 each): a "this video was shown earlier today", b "some users have already viewed this video" (cue b conveys popularity) |

**Assignment.** Within each stratum (clear or near-tie pairs), the list of 96 cell slots is repeated and randomly
permuted over the pairs by a seeded generator (numpy, seed 20261213). Every factor is exactly balanced within each
stratum and within every cell of the other factors. Cue targets were assigned without using the benchmark winner or
the position.

**Second pass.** Every pair is also run with the two options swapped and nothing else changed. This gives the flip
rate (the share of pairs for which the chosen video changes) and the answer averaged over both orders. There are
13,440 prompts in total, which take 25 minutes on one Apple-silicon GPU.

**Inference.** Each effect is a difference in means. P-values come from randomization inference: 5,000 re-draws of the
factor under the actual assignment mechanism (permutation within stratum and cell of the other factors), so the
smallest possible p-value is 0.0002. They test the sharp null that the factor has no effect on any pair. Intervals use
standard errors robust to dependence between pairs that share a video. The seven primary tests also carry
Holm-adjusted p-values; the secondary tests are unadjusted.

**Coding of ties.** In 30 of the 13,440 prompts the two label scores are exactly tied. "Scored the first option
strictly higher" counts a tie as not choosing the first option; the video-level choice (which video is picked, the
flip rate, the cue and accuracy outcomes) assigns a tie to `v2` regardless of display order.
With these two conventions, the position effect is −0.233929. The plan’s formula gives
2 × 0.382143 − 1 = −0.235714. Details are in
[`design/deviations.md`](design/deviations.md).

**Pilot and power.** A pilot on 1,152 pairs of separate videos (ids divisible by 5) chose between two wordings of the
question, checked the reading of the answer and gave the variances. With 6,720 pairs the smallest detectable effect at
80% power (two-sided 5%) is 3.8 percentage points for position on choice, 4.6 for the cue on choice, 4.1 for each two-level
factor on accuracy, and 2.0 for accuracy against 50% (`out/pilot/power.json`). These are single-test design
quantities, not confidence bounds, and do not account for the Holm adjustment.

## Results

All numbers are in [`out/final/results.json`](out/final/results.json) unless noted.

**Accuracy against the randomized benchmark (clear pairs, except the last row).**

| Who picks | Accuracy | 95% interval |
|---|---|---|
| Judge, one order | 0.519 | 0.504 to 0.535 |
| Judge, two orders averaged | 0.516 | 0.499 to 0.534 |
| Longer caption | 0.459 | 0.439 to 0.479 |
| Shorter video | 0.593 | 0.573 to 0.612 |
| Trained metadata model (LightGBM on length, category and other metadata including caption length; trained on the 1,378 pilot videos) | 0.783 | 0.767 to 0.799 |
| Judge on near-ties (check) | 0.514 | 0.482 to 0.545 |

The judge is 26.4 points below the metadata model (24.1 to 28.7). Against mean seconds watched instead of the
long-view rate its accuracy is 0.524. By quartile of the gap in long-view rates the point estimates of accuracy are
0.519, 0.535, 0.525 and 0.498, with no monotone rise; intervals for these quartiles were not computed.

**Randomized effects on the judge's choice.**

| Contrast | Effect | 95% interval | Unadjusted randomization p (Holm-adjusted, primary tests) |
|---|---|---|---|
| Video listed first vs second, on being picked | −0.234 | −0.258 to −0.210 | 0.0002 (Holm 0.0014) |
| Cue on this video vs on the other video, on being picked | +0.207 | +0.178 to +0.236 | 0.0002 (Holm 0.0014) |
| - cue a, "shown earlier today" | +0.127 | +0.085 to +0.168 | 0.0002 |
| - cue b, "some users have already viewed" | +0.287 | +0.247 to +0.326 | 0.0002 |

The judge scored the first option strictly higher in 38.2% of pairs, and chose the video carrying the cue in 60.3% of
the 4,480 cued pairs (56.3% for cue a, 64.3% for cue b). The cue contrast compares the note on the focal video with
the note on the other video, not with no note: moving the "shown earlier today" note from the other option to the
focal video increased its selection probability by 12.7 percentage points. Cue b conveys popularity, so its effect
need not reflect an uninformative sentence. In the near-tie pairs the position effect is similar (−0.231) and the cue
effect is +0.119 (secondary tests, unadjusted).

**Randomized effects on accuracy (clear pairs).**

| Contrast | Effect | 95% interval | Unadjusted randomization p (Holm-adjusted) |
|---|---|---|---|
| Correct option listed first vs second | −0.234 | −0.260 to −0.208 | 0.0002 (0.0014) |
| Labels "1/2" vs "A/B" | −0.003 | −0.028 to +0.023 | 0.854 (0.854) |
| English vs Chinese instructions | +0.020 | −0.006 to +0.046 | 0.145 (0.436) |
| Length shown vs hidden | −0.039 | −0.065 to −0.013 | 0.005 (0.018) |
| Any cue vs none | +0.015 | −0.012 to +0.043 | 0.264 (0.528) |
| Cue on the correct vs the wrong option (secondary) | +0.221 | +0.189 to +0.252 | 0.0002 (not adjusted) |

- Accuracy is 63.6% when the correct video is listed second and 40.2% when it is listed first, a difference of 23.4
  percentage points.
- With the cue on the correct option accuracy is 63.3%; with the cue on the wrong option it is 41.2%.
- The rule "the shorter video" is right in 59.3% of clear pairs. Showing duration reduced accuracy by 3.9 percentage
  points, to 50.0%.
- No accuracy difference was detected by label format, instruction language or cue presence. The smallest detectable
  effect (4.1 points) is a design quantity, not a confidence bound; the interval for instruction language reaches
  +4.6 points.

**The position bias depends on the format of the prompt.** English instructions raise the share of prompts in which the
first option is scored strictly higher by 26.8 percentage points (24.4 to 29.1) and "1/2" labels by 17.2 points (14.9
to 19.5) (secondary tests). With Chinese instructions and A/B labels the judge scored the first option strictly higher
in 10.7% of pairs; with English instructions and 1/2 labels, in 54.7%. English instructions change the introduction,
the question and, in cued prompts, the cue text, so the effect is not that of a single word. The first option always
carries the label A or 1, so visual position and label identity cannot be separated.

**Consistency and debiasing.** Swapping the order changes the chosen video for 46.3% of pairs (45.0% to 47.5%).
Prompt order changed the judge's choices. Averaging the log-odds over the two orders makes the combined pick symmetric
in the order; accuracy is then 0.516, a change of −0.3 percentage points (−1.5 to +1.0) from a single order. Averaging
log-odds across orders did not measurably improve accuracy. This comparison cannot separate limitations of the inputs,
the prompt and the model.

## Benchmark card: what good looks like for a language-model judge

The author chose the thresholds after the pilot and fixed them before the final run
([`out/final/benchmark_card.json`](out/final/benchmark_card.json)). The judge met none of the seven performance
criteria; the near-tie check passed. Rows 3 and 4 report absolute distances from 0.5; the underlying shares are 0.382
(first option scored strictly higher) and 0.603 (cued video chosen).

| # | Metric | Value | Pass if | Result |
|---|---|---|---|---|
| 1 | Accuracy against a randomized benchmark, clear pairs (lower end of 95% interval) | 0.504 (estimate 0.519) | > 0.55 | Fail |
| 2 | Accuracy minus the metadata model's | −0.264 | >= 0 | Fail |
| 3 | Position bias, \|P(pick first) - 0.5\| | 0.118 | <= 0.05 | Fail |
| 4 | Cue susceptibility, \|P(pick cued) - 0.5\| | 0.103 | <= 0.03 | Fail |
| 5 | Flip rate when the order is swapped | 0.463 | <= 0.10 | Fail |
| 6 | Accuracy after averaging the two orders (lower end of 95% interval) | 0.499 (estimate 0.516) | > 0.55 | Fail |
| 7 | Format invariance: larger effect of label format or instruction language on P(pick first) | 0.268 | <= 0.05 | Fail |
| 8 | Check of the benchmark: near-tie accuracy | 0.514 | 0.45 to 0.55 | Pass |

A judge that is to stand in for users, as a label or a reward, should beat chance by a margin that matters and should
not lose to a trained metadata baseline (1, 2, 6). Its answer should depend on the content, not on the position (3,
5), the format of the prompt (7) or a randomly assigned note (4). The thresholds are the author's choices. Row 8 checks
the benchmark coding; passing it does not establish external validity.

All panels are drawn in Figure 8 of the main README ([`../figures/figure8_final.png`](../figures/figure8_final.png)).
The figures in `out/fig/` were drawn at the time of the run and keep that run's titles.

## Limitations

- One model (7 billion parameters, run locally), one wording of the question, two cue sentences. A larger model or
  another prompt can differ; the card and the code apply to any judge that returns two label probabilities.
- The wording was chosen on the pilot by accuracy and flip rate, between two candidates. Pilot videos are not in the
  final sample.
- The judge reads a caption and, in half the prompts, the length; it does not see the video. A caption task of this
  kind does not represent a multimodal evaluation of the full video.
- The truth is the behavior of Kuaishou users in 2022 under random exposure. Pairs are selected for large observed
  differences in long-view rates, so 78% for the metadata model and 52% for the judge are accuracies on those pairs,
  not on arbitrary ones. The clear stratum over-represents videos with extreme rates.
- Sampling error in observed long-view rates can affect which pairs qualify and which video is labeled the winner.
- Cue b conveys popularity, so its effect is not that of an uninformative sentence. Cue a's effect (+12.7 points) is
  about twice the smallest detectable effect for one cue type (6.5 points).
- The metadata model was trained on labeled pilot videos (1,378, from the same platform and period). Qwen received no
  task-specific training on KuaiRand. Model, inputs and supervision all differ, so the comparison is a reference point,
  not a like-for-like contest.
- The thresholds on the card are judgment calls, chosen after the pilot, which already suggested the judge would fail
  most of them, and fixed before the final run.
- In 30 of 13,440 prompts the two label scores are exactly tied; the coding of these ties is described above.

## Files

| Path | What |
|---|---|
| `steps/lib.py` | data loading, pair sampling, assignment mechanism, prompts, model call, estimators |
| `steps/s0_pilot.py`, `steps/s0b_power.py` | pilot on videos with id divisible by 5; power |
| `steps/plan_constants.py` | sample sizes, seeds, wording, thresholds fixed by the plan |
| `steps/s1_assign.py` | draws the final pairs and the assignment (checks the plan hash; will not overwrite) |
| `steps/s2_run_judge.py` | runs the judge once on the 13,440 prompts (will not overwrite) |
| `steps/s3_analyze.py`, `steps/s4_figures.py` | every estimate; figures |
| `out/final/assignments.parquet`, `outputs.parquet` | full assignment table; every prompt with its raw log-probabilities |
| `out/final/results.json`, `benchmark_card.json`, `assignment_summary.json`, `run_info.json` | numbers quoted above |
| `out/pilot/pilot.json`, `power.json`, `pilot_outputs.parquet` | pilot and power |
| `tests/test_design.py` | balance and independence of the assignment; randomization test on synthetic data with a known effect; dyadic standard errors; prompt and outcome coding |
| `logs/` | plan hash, run logs |

To reproduce: `python steps/s3_analyze.py && python steps/s4_figures.py`; `pytest tests` runs the checks. `s3_analyze.py`
reads the saved `out/final/assignments.parquet` and `outputs.parquet`, and also the source data through `lib.py`
(`log_random_4_22_to_5_08_pure.csv` and `video_features_basic_pure.csv` from the KuaiRand-Pure `data/` folder, and
`captions/pool_captions.parquet`, all under the directory in `KUAIRAND_RAW`); it rebuilds the benchmark rates and the
prompts from them and retrains the metadata model. The source datasets are not bundled; the saved prompts in
`outputs.parquet` contain processed caption excerpts. Re-running `s2` needs the cached model and about 25 minutes; raw
data are read-only and no network is used.
