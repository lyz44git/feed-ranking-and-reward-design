# Analysis plan

Written on 2026-12-11 after the pilot and before any step was run on the final users. The SHA-256 of this file and a
timestamp are in `logs/plan_hash.txt`; `src/cvlib.py::guard` refuses to load the final users unless they match.
Later changes go in `design/deviations.md`.

These are analyses of a public dataset (KuaiRand-Pure, Gao et al. 2022). The platform inserted random videos into
its feed and released the logs. Nothing here was designed, run or deployed by the author.

## What was known when this was written

- Descriptive counts of the whole release (rows, users, dates, video features): `out/release/descriptives.json`.
- Every result on the **pilot users** (user_id divisible by 5; 5,457 users) in `out/pilot/`. The pilot was used to
  choose every setting below.
- Nothing computed on the final users.

## Data and samples

- Logs: random exposures 22 Apr-8 May 2022 (`is_rand = 1`, a video drawn from a pool of 7,583), and the standard
  feed 9 Apr-8 May. Exposures used for values and treatments: main feed only (`tab = 1`), as in the earlier project.
  Next-day and same-day activity outcomes in Study B count logged exposures in all tabs and both kinds of log.
- **Final users:** user_id not divisible by 5. Split by user 50/10/40 with seed 20261124 (the earlier project's
  split): the first 60% are the **choosing users**, the last 40% the **held-out users**.
- Outcomes of an exposure: watch seconds (`play_time_ms / 1000`, not capped; primary) and long view (secondary).
- Content groups: first tag (the tag field is multi-valued for 1,791 videos; the first is used; 44 levels),
  upload type, video type, duration bucket (cut at 7, 18, 60, 180 s), music type. Levels with fewer than 20 pool
  videos are pooled into "other". Video level: each of the 7,583 videos.

## Study A. Content value: feed log against random exposure

**A1 Randomization check** (`steps/a1_randomization.py`). In the random exposures, regress each of 11 characteristics
of the exposed video (log duration, ad flag, log count of 9-21 Apr feed exposures, five largest tags, two largest
upload types, the video's randomized value measured on other user folds) on 32 user covariates (profile features,
9-21 Apr activity, watch time and long-view rate), date fixed effects, user-clustered errors; joint Wald test per
characteristic. Same regressions in the standard feed of the same dates. Plus: mean share of the user's 9-21 Apr
exposures that had the exposed video's tag, against 500 permutations of videos across exposures within date.
*Rule A1:* randomization "passes" if the smallest Bonferroni-adjusted joint p-value in the random log exceeds 0.05
and the permutation p-value exceeds 0.05. Reported without a rule: the same statistics for the standard feed;
uniformity of draws over the pool; how often a random draw repeats a video the user has already seen.
Pilot: passes (smallest adjusted p = 1.0, permutation p = 0.19; median F 0.96 random against 8.7 standard).
The pilot also showed that random draws almost never repeat a video the user has seen (0.06% against 1.7% expected
under draws with replacement), so the randomized value of a video is its value for users who have not seen it.

**A2 Values** (`steps/a2_value.py`). Per video and per group: mean outcome over random exposures (randomized
value) and over standard-feed exposures 9 Apr-8 May (feed-log value), each shrunk by normal-normal empirical Bayes
(method of moments). Primary configuration: watch seconds, feed log 9 Apr-8 May. Also reported: long view; feed log
restricted to 22 Apr-8 May (same dates as the random exposures). Videos are eligible for video-level comparisons
with at least 10 feed exposures in the users concerned (pilot used 3 because it has a quarter of the users); 1 and
30 are reported as sensitivity.

Headline statistics, all to be reported:
1. Spearman correlation between feed-log and randomized values across eligible videos; the same corrected for
   sampling noise (correlation across independent user halves divided by the root of the two split-half
   reliabilities).
2. Split-half (by user) reliability of each value, with the Spearman-Brown full-sample reliability.
3. Share of the feed-log top decile that is not in the randomized top decile, next to the same share between two
   independent halves of the random data (the noise benchmark), and next to the choose/held-out version (ranking from
   the choosing users, yardstick from the held-out users' random exposures).
4. Mean watch seconds, in the held-out users' random exposures, of the top decile of videos chosen by the feed log
   against the top decile chosen by random exposures (both from the choosing users). **Primary video-level number.**
5. Per group: feed-log and randomized value, each relative to its log's overall mean; the relative gap (feed minus
   random) with interval; a group is "overstated" ("understated") if the interval of the relative gap is above
   (below) zero; a group "flips" if it is above the overall mean in one log and below in the other, both with
   intervals excluding zero. Spearman correlation across groups.

Intervals: user-clustered. Group means use 500 bootstrap draws of users (percentile). Video-level statistics compare
noisy estimates; on the pilot the percentile bootstrap intervals did not contain the point estimates, because a
resample holds fewer distinct exposures than the sample and so is noisier. They use a delete-one-group jackknife over
50 random groups of users instead.

**A3 Adjusting the feed log** (`steps/a3_adjust.py`), watch seconds, choosing users' feed log only, at video and tag
level: (a) regression on user covariates with unit fixed effects, evaluated at population-average covariates;
(b) user fixed effects (two-way); (c) inverse-propensity weights from a classifier separating real (user, video)
pairs from the same users with shuffled videos (LightGBM, 5 folds by user, weights capped at their 99th percentile);
(d) doubly robust: LightGBM outcome model plus the weighted residual mean. Covariates: profile features, the user's
feed volume and mean watch time, and the user's share of feed exposures in the video's tag and duration bucket,
computed from the other half of the user's rows. At tag level also: equal weight per video within tag.
Reported for every method: Spearman with the held-out randomized value; held-out value of its top decile; and the
**share of the gap closed** = (method − naive feed log) / (random exposures − naive feed log) on each metric and on
the A4 gain. No rule; the hypothesis is that simple adjustments close little of the gap (pilot, video level: doubly
robust 0.28 of the Spearman gap and 0.18 of the top-decile gap; the other three between −0.11 and 0.14).

**A4 Decision** (`steps/a4_decision.py`). Move a share s of exposures from the lowest-valued content to the
highest-valued (bottom groups emptied in rank order until s is removed; top groups at most doubled in rank order
until s is added), ranking from the choosing users by (i) feed-log value, (ii) randomized value, (iii) each
adjustment. Result: mean watch seconds of the held-out users' random exposures re-weighted to the new mix, against
their actual mean. **Primary: tag level, s = 10%.** Also s = 5% and 20%, and video level. Intervals: bootstrap of
held-out users given the ranking; for (ii) − (i) a jackknife over all users that re-makes both rankings.
*Rule A4:* randomized ranking beats feed-log ranking if the jackknife interval of (ii) − (i) at tag level, s = 10%,
is above zero. Pilot: +0.375 s (0.305 to 0.445) on a baseline of 6.97 s. This is a re-weighting of measured outcomes
under uniform random exposure; it ignores satiation and any response of the feed, and is not a forecast.

**A5 Scale** (`steps/a5_scale.py`). Counts of exposures and distinct videos behind the values. Keep at most k = 2,
5, 10, 20, 40, 80 random exposures per video among the choosing users (10 random subsets each) and score the
resulting ranking on the held-out users, next to the feed-log ranking: the smallest k at which random exposures beat
the feed log on the held-out top-decile value is reported. Also the headline Spearman on videos that fewer than 5% of
users had already seen.

## Study B. From same-day experience to next-day activity (`steps/b1_return.py`)

**Treatment.** Value of each drawn video = shrunk mean watch seconds over random exposures of users in the other four
of five user folds (so it does not use the user's own behaviour; leave-one-user-out is run as a sensitivity), in SD
units across draws, minus its expectation over the videos that user had not yet seen, centred within date × fold.
A draw is **low-value** if its video value is in the bottom fifth of draws.

**Designs.**
- *Per draw, same day.* Each random draw is one observation. Outcomes after the draw's timestamp, same calendar
  day, all logs: number of later exposures and later watch seconds (winsorized at the 99th percentile), any later
  exposure ("day continues"), next logged exposure within 30 minutes (session proxy). Own watch seconds and long view
  on the draw itself are the short-run metrics. Date × fold fixed effects; user-clustered errors. No conditioning on
  the day's draw count, which is itself an outcome.
- *Per user-day, next day.* User-days 22 Apr-7 May with at least one draw. Treatment: sum over the day's draws of
  centred value (per-draw effect in SD units), or centred count of low-value draws (effect per additional low-value
  insertion). Outcomes on day t+1 from all logs: any logged exposure (**primary outcome**, chosen on the pilot: 78.7%
  of user-days, the most precisely estimated), log(1 + exposures), exposures and watch seconds (winsorized at the
  99th percentile). **Main specification:** date × fold, draw-count (exact to 30, then 31-50, 51+) and user fixed
  effects; errors clustered by user. Sensitivity, all reported: without user effects; date only; date and user only;
  date and count with day t−1 activity as controls; treatment as the mean value / low-value share; first draw of the
  day only; long view as the value measure; leave-one-user-out value; without the unseen-pool centring.

**Checks.**
- *Placebo:* the same regressions with day t−1 outcomes; per draw, the number of exposures earlier the same day.
  *Rule B-placebo:* passes if |t| < 1.96 for "any exposure on day t−1" in the main specification, for the value sum and
  for the low-value count, and the permutation p-values exceed 0.05. All three day t−1 outcomes are reported.
  The pilot is borderline and this is stated plainly: with date and count effects only, the value sum has t = −2.5 on
  day t−1 activity; with user effects, t = −1.6 (activity), −1.9 (log exposures), −2.4 (watch seconds). The per-draw
  placebo and all balance tests pass on the pilot. The cause was not identified (it is not the leave-out method and
  not the unseen-pool centring; it is not stable across dates), which is why user effects are in the main
  specification and day t−1 controls are a named sensitivity. If the placebo fails on the final users, the next-day
  estimates are reported as not cleanly identified, next to the version with day t−1 controls.
- *Balance:* joint Wald test of each treatment on the 32 user covariates (date × fold and count effects).
- *Randomization inference:* 500 permutations of videos across draws within date × fold, recomputing treatments.
- *Minimum detectable effect:* 2.8 × standard error (80% power, 5% two-sided), in outcome units and as % of the mean.

**Surrogate question.** Short-run metric: the user's watch seconds on that day's draws (and total same-day watch
seconds). Reported: the randomized effect of draw value on the short-run metric; the randomized effect on each
next-day outcome; the effect a surrogate analysis would predict = (effect on the short-run metric) × (observational
slope of the next-day outcome on the short-run metric, with and without user effects), labelled as model-implied; and
whether the prediction lies inside the randomized interval. Plain statement to be made: whether a decision based on
the short-run metric (sign and rough size) would have matched the randomized next-day result.

**Low-value insertions (guardrail analogue).** The random insertions are organic videos, not advertisements; this is
described only as an analogue of inserting lower-relevance items. Reported: effect of a low-value draw (against other
draws) on the per-draw same-day outcomes, and effect per additional low-value draw on next-day outcomes in the main
specification, each with user-clustered interval, the placebo, the permutation p-value and the minimum detectable
effect.

**Limits known in advance.** The release logs only exposures to the 7,583 pool videos, so "activity" is activity on
pool videos (mostly the random insertions themselves, whose number tracks how much the user uses the feed); a user
can use the app with no logged exposure. Users were selected by the dataset's authors and are mostly highly active.
The dose is small: one or a few videos among a day's viewing.

## Reporting

Every statistic named above is reported, including nulls and results against the hypotheses. Figures: (1) feed-log
against randomized value, videos and tags; (2) reallocation gain by ranking source; (3) randomization check and
scale; (4) Study B effects on short-run, next-day and placebo outcomes. Numbers in the README come from `out/final/`.
