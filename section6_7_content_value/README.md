# How a feed log and random exposures rank content, and what follows a random draw

**Takeaway.** In a public short-video dataset in which the platform inserted random videos into its feed, the standard
feed's log (the feed log below) and the random exposures rank videos differently by watch time per exposure. The top
decile (top 10%) of videos by feed-log value is watched for 10.0 seconds per random exposure on held-out users,
against 15.3 for the top decile chosen from random exposures. Across 5,254 videos, 80% of the feed log's top decile
is outside the random-exposure top decile. Regression, fixed-effect, propensity and doubly robust adjustments of the
feed log recover at best about 16% of the video-level rank-correlation gap. A randomly drawn video one standard
deviation higher in score is watched 3.2 seconds longer. No change is detected in the probability of a pool-video
exposure the next day; next-day watch seconds on pool videos show a negative estimate that is matched by a similar
association on the day before the draws. The release logs only a pool of 7,583 videos, which account for 0.82% of
these users' exposures in the complete logs, so the next-day outcomes measure activity on pool videos, not whether a
user came back.

Everything here is a re-analysis of public logs (KuaiRand; [Gao et al.
2022](https://doi.org/10.1145/3511808.3557624)). Kuaishou ran the random insertions and released the data. The
author designed and conducted the offline analysis of the public logs.

## Questions

- **Study A.** Which content does the feed log rank higher or lower than random exposures do? Can a simple adjustment
  of the feed log recover the random-exposure ranking?
- **Study B.** When a user happens to draw better or worse videos at random, does anything change afterwards, the same
  day or the next? Do content groups that move the short-run metric also move the next-day outcome? What follows a
  bottom-fifth draw?

"Content value" throughout means **mean watch seconds per exposure under random exposure** (or the long-view rate,
with a long view defined as in the main README, as a secondary outcome): the mean when the video is shown to a user
who did not choose it and for whom the recommender did not choose it. It is not a licensing value, revenue or return
on spend. Tags are anonymized ids and are not interpreted as genres.

## Data

KuaiRand-Pure covers 27,285 users of the Kuaishou app, with logs dated 9 April to 8 May 2022, and a pool of 7,583
videos. From 22 April a small share of feed recommendations was replaced by a video drawn from the pool
(`is_rand = 1`); these are the random exposures. The Pure release keeps **only exposures to the 7,583 pool videos**,
random or not.

- Samples follow sections 1 to 5 of this repository, which had already used the final users' logs. The settings of
  the original plan were chosen on the **pilot users** (user id divisible by 5; 5,457), and results are for the
  **final users** (21,828). Final users are split 60/40 by user into a ranking sample of **choosing users** (13,096)
  and **held-out users** (8,732).
- In the main feed the final users have 942,648 random exposures on 7,529 distinct videos (median 128 per video) and
  842,334 standard-feed exposures on 7,228 videos (median 28) (`out/final/a5_scale.json`, `a2_value.json`).
- Study B's coverage audit uses KuaiRand-1K, the complete logs (all videos) of users 0 to 999 of the same release,
  with the same ids. Of these users, 800 are final users, with 9.4 million exposures; 791 of them have draws that
  enter the full-log regressions.

## Method

`design/analysis_plan.md` was hashed before the first final-sample run of these sections. After those results had
been seen, `design/analysis_plan_addendum.md` was hashed before the analyses it adds were run (`logs/plan_hash.txt`);
the code refuses to load final users if the original plan's hash does not match. Changes and corrections are in
`design/deviations.md`.

**Study A.** For each video and each content group, the random-exposure value is the mean outcome over random
exposures and the feed-log value the mean over standard-feed exposures, each shrunk by empirical Bayes. Rankings are
made on the choosing users and scored on the held-out users' random exposures, so a ranking never sees the outcomes
it is scored on. Intervals are clustered by user: a bootstrap for group means, and a delete-one-group jackknife for
video-level statistics, because a bootstrap resample of noisy video estimates is noisier than the sample. Adjustments
of the feed log use the choosing users' feed log only: regression on user covariates, user fixed effects,
inverse-propensity weights from a classifier that separates real user-video pairs from shuffled ones, and a doubly
robust combination with a gradient-boosted outcome model.

**Study B.** A drawn video's score is its shrunk mean seconds watched over the random exposures of users in *other*
folds of users; the video means come from other user folds, although the shrinkage, standardization and cutoffs use
the whole sample. Treatments are reduced form only: the score of a drawn video in standard deviations (SD), or whether
it is in the **bottom fifth** of the score. Same-day outcomes are measured per draw, after the draw's timestamp.
Next-day outcomes are measured per user-day against the day's sum of centered scores (each score in draw-level SD),
or the centered count of bottom-fifth draws, with date, draw-count and user fixed effects and errors clustered by
user. The day's number of draws can itself depend on earlier draws. No effect of "watch experience" on later activity
is estimated; the random content could act through other channels. The random pool includes 76 videos typed as AD in
the release (9,294 of the final users' main-feed random exposures); they are not excluded, and the analysis does not
identify an effect of ad insertion.

## Results: Study A

**Randomization check: the plan's rule is not met** (`out/final/a1_randomization.json`, `a1b_unseen_pool.json`). User
covariates should not predict which video a user draws. Across 11 video traits the median F statistic is 1.16 in
random exposures against 28.9 in the standard feed of the same dates, and the largest partial R² in random exposures
is 0.00009 (0.002 to 0.047 in the standard feed). Two of the 11 joint tests nevertheless reject after Bonferroni
correction (smallest adjusted p = 0.00002); one of them is the drawn video's score measured on other user folds, the
treatment of Study B. The mean past exposure share for the drawn tag (the share of the user's 9 to 21 April exposures
that had the drawn video's tag) was 0.7% below the permutation mean (permutation p = 0.002). The rule set in the plan
is therefore not met. Random draws rarely repeat a video the user has seen (0.07% of draws, against 1.6% if drawn
with replacement). A follow-up diagnostic, added after the rule was seen to fail, subtracts from each trait its mean
over the user's unseen videos, among the videos that appear in the random log. After Bonferroni correction no test
then rejects (smallest adjusted p = 0.26), and the adjusted permutation p for the tag share is 0.54. The diagnostic is
consistent with fewer repeat exposures. The available data do not establish equal selection probabilities among
unseen videos. Draws are also not uniform over the pool: 296 videos have under half the expected number of exposures.

**Video level** (`out/final/a2_value.json`; seconds watched; feed log from 9 April to 8 May; Figure 1A).

| | Estimate | 95% interval |
|---|---|---|
| Rank correlation, feed-log value against random-exposure value (5,254 videos with at least 10 feed-log exposures) | 0.45 | 0.43 to 0.46 |
| Noise-adjusted Pearson correlation of split-half means | 0.40 | 0.36 to 0.45 |
| Reliability of the random-exposure value (split-half by user, Spearman-Brown) | 0.80 | 0.72 to 0.87 |
| Reliability of the feed-log value | 0.85 | 0.82 to 0.88 |
| Feed log's top decile outside the random-exposure top decile (5,254 videos) | 80% | 73% to 87% |
| Benchmark: two halves of the random exposures disagree on their top decile | 48% | 39% to 58% |
| Seconds watched per random exposure on held-out users, top decile chosen by the feed log (4,392 videos eligible in the ranking sample) | 10.0 | 9.0 to 11.0 |
| Same, top decile chosen by random exposures | 15.3 | 14.2 to 16.3 |
| Same, difference | 5.2 | 4.0 to 6.5 |
| Same, all 4,392 videos | 7.8 | 7.6 to 8.0 |
| Seconds watched per exposure, feed log over random exposures | 3.8× | 3.76 to 3.86 |

The two rankings disagree more than the split-half benchmark suggests; the split-half comparison requires feed-log
and random exposures in both halves, so the two comparisons use different eligibility criteria. With long view as the
outcome the rank correlation is 0.31, and the held-out long-view rate of the top decile is 12.7% when it is chosen by
the feed log against 21.2% when it is chosen by random exposures. Restricting the feed log to the dates of the random
exposures gives a correlation of 0.51 (2,594 eligible videos) and a held-out gap of 3.2 seconds (1.0 to 5.5).
Requiring 1 or 30 feed-log exposures instead of 10 gives 0.38 and 0.50. On the 5,097 videos exposed to under 5% of
users over the window, the correlation is 0.44.

**What the gap in level reflects.** The 3.8× gap in level mixes how the feed picks videos for a user with a different
mix of users and a different exposure context. Reweighting the feed log so that each user counts as in the random
exposures does not shrink it: the ratio becomes 4.5× (4.45 to 4.57), and 4.1× on common dates. The relative gaps
between tags barely move (a correlation of 0.96 between raw and reweighted). This rules out only that one reweighting
as the explanation. What remains includes the feed's choice of videos for each user and the context of an exposure
(position, dates, repeat viewing), which these data cannot separate (`out/final/a6_user_mix.json`).

**Content groups** (Figure 1B). Each group's value is expressed relative to its own log's average.
- *Tags (38 groups):* rank correlation 0.66 (0.62 to 0.71). The interval of the relative gap shows the feed log above
  the random exposures for 10 tags and below for 25. Four of 38 tags met the interval-based reversal criterion (in
  each log, the interval of the tag's deviation from that log's average excludes zero, with opposite signs). Tag 3
  has the largest positive gap: 1.59 times the feed-log average but 0.89 times the random average. Tag 9 has the
  largest negative gap: 0.87 in the feed log, 1.35 at random. Tags 12 and 17 also meet the criterion (below average
  in the feed log, above at random).
- *Duration:* the order is the same in both logs, but the feed log exaggerates length: videos of 180 s or more are
  1.69 times average in the feed log and 1.17 at random; videos of 7 to 18 s are 0.33 and 0.66.
- *Upload type (11):* rank correlation 0.79; none met the reversal criterion, although the point estimates of
  ShareFromOtherApp (0.97 and 1.22) are on opposite sides of the average. *Video type:* ads are 1.35 in the feed log,
  1.08 at random. *Music type (5):* 0.80; one met the reversal criterion (videos with no music type).

**A reweighting decision** (`out/final/a4_decision.json`, Figure 2). The decision moves 10% of the exposure weight
from the lowest-ranked to the highest-ranked tags, and the held-out users' 369,177 random exposures are reweighted to
that mix. Gains are relative to the same unweighted baseline (6.99 seconds watched per exposure).

| Ranking taken from | Gain, tags | Gain, videos |
|---|---|---|
| Feed log | +0.19 s (2.7%) | +0.45 s (6.4%) |
| Random exposures | +0.57 s (8.1%) | +1.05 s (15.0%) |
| Random minus feed log | +0.38 s (0.28 to 0.49) | not shown (see below) |

The rule set in the plan, that the interval of the tag-level difference lies above zero, is met. The difference is
+0.19 s when 5% of the weight moves and +0.42 s when 20% moves. At the video level, the script's interval for the
difference (`random_minus_feed` in `a4_decision.json`) re-ranks videos with the feed log restricted to choosing users
who have main-feed random exposures, a different user set from the rankings in the two rows above, so its point
estimate does not equal the difference of those rows; it is not reported here. The reweighting changes the weights of
observed random exposures and leaves their outcomes fixed. It ignores satiation and any reaction of the feed, and it
is not a forecast of a deployed change.

**Adjusting the feed log mostly does not recover the random-exposure ranking** (`out/final/a3_adjust.json`,
`a4_decision.json`).

| Share of the feed-log-to-random gap closed | Regression on user covariates | User fixed effects | Inverse propensity | Doubly robust |
|---|---|---|---|---|
| Videos: rank correlation with held-out random-exposure value (0.40 → 0.67) | −4% | 2% | −1% | 16% |
| Videos: held-out value of the top decile (10.0 → 15.3 s) | 7% | 8% | 6% | 7% |
| Videos: reweighting gain, 10% moved | 1% | 4% | 0% | 15% |
| Tags: rank correlation with held-out random-exposure value (0.68 → 0.96) | 5% | −1% | 7% | 7% |
| Tags: reweighting gain, 10% moved | 4% | −1% | 4% | 96% |

At the tag level the result depends on the decision. At 10% reweighting the doubly robust tag ranking closes 96% of
the gain gap (99% when 5% of the weight moves, 68% when 20% moves), but only 7% of the rank-correlation gap. This
reweighting depends on the tags at the top and bottom of the ranking. The video-level adjustments close at best about
16% of the rank-correlation gap and about 8% of the top-decile watch-time gap.

**Scale** (`out/final/a5_scale.json`, Figure 3B). With up to two random exposures per video (15,007 in total), the
selected top decile averaged 10.6 s versus 10.0 s for the ranking from the choosing users' whole feed log of 501,585
exposures; up to 10 per video give 12.6 s, up to 40 give 14.4 s, and all 573,471 give 15.3 s. The rank correlation
with the held-out value is lower with few exposures: 0.18 with up to 2 per video and 0.67 with all, against 0.40 for
the feed log.

## Results: Study B

**What the outcome measures.** The Pure release logs only pool videos. The coverage audit uses the complete logs of
800 final users (`out/final/b2_full_log_audit.json`): pool videos are 0.82% of their exposures and 0.87% of their
watch seconds. "Any exposure in the full log" below means an exposure to any video in the complete logs; it is not a
visit or a measure of retention. On 22 April to 8 May, users have an exposure in the full log on 92.6% of user-days
and appear in the Pure logs on 61.0%; **81% of the user-days with no pool-video record have an exposure to another
video**; the two indicators of activity have a correlation of 0.35 (0.50 for log exposures). "Next-day activity on
pool videos" is therefore a noisy and incomplete proxy, which mostly reflects whether a random insertion happened to
be logged. It should not be read as retention, return or churn. All next-day results below carry this caveat; the
version on complete logs follows.

**Same day, per draw** (851,258 draws, 21,567 users; `out/final/b1_return.json`, Figure 4).

| Outcome after the draw (pool videos) | A draw 1 SD higher in score | A bottom-fifth draw (against others) | Smallest detectable effect (bottom fifth) |
|---|---|---|---|
| Seconds watched on the draw itself (mean 6.95) | +3.15 (3.06 to 3.25) | −3.83 (−3.93 to −3.72) | |
| Later exposures the same day (mean 7.80) | +0.012 (−0.010 to 0.034) | −0.050 (−0.106 to 0.005) | 0.080 (1.0%) |
| Seconds watched later the same day (mean 52.7) | −0.03 (−0.21 to 0.14) | −0.004 (−0.47 to 0.46) | 0.66 (1.3%) |
| Any later exposure the same day (mean 0.838) | −0.0002 (−0.0010 to 0.0006) | −0.0007 (−0.0027 to 0.0013) | 0.0028 (0.3%) |
| Next exposure within 30 minutes (mean 0.571) | −0.0002 (−0.0012 to 0.0009) | −0.0007 (−0.0033 to 0.0020) | 0.0037 (0.7%) |
| Seconds watched from the draw to the end of the day, draw included | +3.02 (2.82 to 3.21) | −3.72 (−4.19 to −3.24) | |
| Placebo: exposures earlier that day | +0.011 (−0.010 to 0.032) | −0.035 (−0.090 to 0.019) | |

*Substitution.* The estimated difference was 3.15 seconds on the draw and 3.02 seconds from the draw through the end of
the day, including the draw (−3.83 and −3.72 for a bottom-fifth draw). The two outcomes are winsorized separately, so
they do not add up exactly. This holds for pool videos only. The complete logs cannot answer the question: later
same-day watch time on all videos averages 4,271 s, the estimate is +11 s (−34 to +57) per SD of draw score, and the
smallest detectable effect is 65 s, some twenty times the estimate on the draw itself.

**Next day, per user-day** (163,259 user-days; 78.4% have a pool-video exposure the next day).

| Outcome on day t+1 (pool videos) | Per unit of the day's sum of centered scores | Per unit of the centered count of bottom-fifth draws, within draw-count category |
|---|---|---|
| Any exposure (primary) | −0.0001 (−0.0008 to 0.0006) | −0.0003 (−0.0021 to 0.0014) |
| Smallest detectable effect | 0.0010 (0.13% of the mean) | 0.0025 (0.31%) |
| Log exposures | −0.0002 (−0.0021 to 0.0017) | −0.0011 (−0.0058 to 0.0036) |
| Seconds watched | −0.20 (−0.38 to −0.01) | +0.18 (−0.28 to 0.65) |

No change in the probability of a pool-video exposure the next day is detected. The design could detect changes of
0.10 percentage points per unit of the summed score and 0.25 points per bottom-fifth draw at 80% power; an interval
that includes zero is not evidence of equivalence and does not bound the effect. The permutation diagnostics (videos
permuted across draws within date and fold, 500 times, without keeping each user's own candidate set) give p = 0.85
and 0.71. The intervals also included zero in the sensitivity analyses: without user effects, without the draw-count
control, with controls for day t−1, with only the first draw of the day, with long view used to score videos, with
leave-one-user-out scores and without the unseen-video adjustment (all in `b1_return*.json`); the point estimates
differ across these versions.

**Checks.**
- *Placebo set in the plan (any exposure on day t−1): passes.* +0.0001 (t = 0.29) for the summed score and −0.0005
  (t = −0.50) for bottom-fifth draws; permutation diagnostics p = 0.76 and 0.58.
- *Placebo on seconds watched: does not pass.* Seconds watched on day t−1 show −0.20 (−0.38 to −0.02), similar to the
  estimate for day t+1 (−0.20). This similar prior-day association complicates interpretation of the next-day watch
  seconds estimate. Without user effects the next-day coefficient is −0.03.
- *Balance:* tests of draw score and bottom-fifth counts on 33 user covariates (the plan lists 32; see
  `design/deviations.md`) did not reject (joint p = 0.42, 0.12, 0.48, 0.18).
- *Pilot:* the day t−1 placebo was borderline on the pilot users (t = −1.6 to −2.5); it is not on the final users.

**Complete logs** (800 users in the coverage audit; the regressions include the 791 with eligible draws, 5,945
user-days and 30,424 draws; `out/final/b2_full_log_audit.json`). With any exposure in the full log on the next day as
the outcome (97.2% of user-days), the estimate is −0.0012 (−0.0033 to 0.0009) per unit of the summed score and
+0.0003 (−0.0043 to 0.0050) per bottom-fifth draw, with smallest detectable effects of 0.0030 and 0.0066. For log
exposures the estimates are −0.008 (−0.023 to 0.008) and +0.031 (−0.006 to 0.068). No change is detected, with about
a twentieth of the users, so effects several times larger than in the Pure analysis cannot be excluded. One placebo
does not pass here either: any exposure in the full log on day t−1 has t = −2.4 for the summed score. Per draw, the
intervals for two session measures (the next exposure to any video within 5 minutes and within 30 minutes) include
zero: −0.003 (−0.007 to 0.002) and 0.000 (−0.003 to 0.003) per SD.

**Short-run and next-day patterns across content groups.** For each randomized content group (five fifths of videos
by score; 38 tags), the effect of drawing a video of that group was estimated on the watch time of the draw itself and
on next-day pool exposure. 28 of 38 tag-level intervals excluded zero for current watch time, versus 1 of 38 for
next-day pool exposure; for the five fifths, 5 of 5 against 0 of 5. The draw-weighted correlation across groups
between the two sets of effects is 0.14 for the fifths and −0.06 for tags; no inference is made on it. This is a
descriptive comparison of reduced-form effects. It neither validates nor rules out same-exposure watch time as a
proxy for later activity, and it is not a claim about how watching today affects activity tomorrow.

**Bottom-fifth draws.** A bottom-fifth draw is watched for 3.9 s on average against 7.7 s for other draws; the
regression estimate is −3.8 s. Beyond the exposure itself no change is detected: later same-day pool-video exposures
change by −0.6% (−1.4% to +0.1%; permutation diagnostic p = 0.10), any later exposure by −0.07 points (−0.27 to
+0.13), and next-day pool-video activity by −0.03 points (−0.21 to +0.14) per unit of the centered count of
bottom-fifth draws. The intervals are narrow for pool-video outcomes and wide for any exposure in the full log.

## Limitations

- **Coverage.** Study B's outcomes cover pool videos, which are 0.82% of these users' exposures and 0.87% of their
  watch seconds in the complete logs. The absence of a detected next-day change concerns activity on pool videos. It
  does not say that content quality is irrelevant to retention, and the check on complete logs is too small to settle
  that.
- **Dose.** A user-day has 5.2 random draws on average. A sustained change in the quality of the feed could have
  effects different in kind.
- **The random draws are not shown to be uniform.** Draws rarely repeat a video the user has seen, and the plan's
  randomization rule was not met. The follow-up diagnostic is consistent with fewer repeat exposures, but the data do
  not establish equal selection probabilities among unseen videos.
- **The gap between the feed log and random exposures is not only selection.** It also reflects exposure context and
  dates. Standardizing to a common user mix did not shrink the gap, which rules out only that one reweighting; the
  rest cannot be separated.
- **The reweighting result is offline,** valid for marginal changes in the weights of observed random exposures, with
  no satiation, no interference between exposures and no response by the recommender.
- **The adjustments are simple ones,** made with the user features in the release. Richer propensity models with the
  recommender's own scores might do better; the release does not have them.
- **One app, one month, a pool of 7,583 videos,** with users selected by the dataset's authors and mostly highly
  active. Content value is engagement per exposure and says nothing about cost, revenue or licensing.
- **Placebos.** Two placebo outcomes do not pass (seconds watched on day t−1 in the Pure logs; any exposure in the full
  log on day t−1). Neither is the outcome named in the plan's rule, but both are reported.

## Reproduce

```
python steps/s0_build_cache.py                 # raw CSVs (read-only) -> cache/*.parquet
sh run_all.sh pilot                            # every step on the pilot users
sh run_all.sh final                            # every step on the final users (needs the hashed plan)
python -m pytest tests -q                      # estimators on synthetic data with known truth
```
`KUAIRAND_DIR` points to the KuaiRand-Pure `data/` folder. For `steps/b2_full_log_audit.py`, extract
`KuaiRand-1K.tar.gz` into `cache/kuairand_1k/` (the feature-statistics file is not needed). One command per step:
`python steps/<step>.py --sample pilot|final`, for `a1_randomization`, `a1b_unseen_pool`, `a2_value`, `a3_adjust`,
`a4_decision`, `a5_scale`, `a6_user_mix`, `b1_return` (also with `--quality long_view`, `--leave-one-out`,
`--no-unseen-adjustment`), `b2_full_log_audit`, `s9_figures`. Every number above is in `out/final/*.json`.

## Figures

- `out/fig/fig1_feed_vs_random_value.png`: feed-log against random-exposure value, videos and tags.
- `out/fig/fig2_reallocation_gain.png`: gain from reweighting 10% of exposures, by the source of the ranking.
- `out/fig/fig3_randomization_and_scale.png`: randomization check; random exposures per video against the feed log.
- `out/fig/fig4_same_day_and_next_day.png`: Study B estimates for same-day, next-day and placebo outcomes.
