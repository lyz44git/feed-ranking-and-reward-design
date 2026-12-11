# Addendum to the analysis plan

Written on 2026-12-11 after the first final run of steps a1-a5 and b1, and before any of the analyses below was run
on the final users. Its SHA-256 and timestamp are appended to `logs/plan_hash.txt`. The original plan is unchanged.

## What was known when this was written

- All final results of the original plan (`out/final/a1..a5, b1*.json` from the first final run).
- From the first final run of b1: the per-draw effects on the draw's own watch seconds and on later same-day watch
  seconds (the two parts of the substitution outcome in B-3 below) and all next-day and placebo estimates.
- Structure only of KuaiRand-1K (file list, column names, that its users are users 0-999 of the Pure release with
  the same user and video ids, row counts). No outcome from the complete logs had been tabulated.
- Pilot results of a1b and a6 below.

## Why

The Pure release keeps only exposures to the 7,583 pool videos. A user-day with no Pure record is not a day
without app use. The Study B outcomes are therefore renamed everywhere "activity on pool videos observed in the Pure
logs", and the following are added.

## B-1. Coverage audit and Study B on complete logs (`steps/b2_full_log_audit.py`)

Sample: final users among users 0-999 (complete logs in KuaiRand-1K); pilot users among them are used only to test
the code. Treatments are exactly those built by b1 (same video values from the full final sample, same centring).
- *Coverage:* on the user × day grid 22 Apr-8 May: share of days truly active (any exposure to any video), share
  active on pool videos, share of pool-inactive days that are truly active, correlations of the indicators and of
  log exposures (raw, and within user and date); share of all exposures and watch seconds that are on pool videos.
- *User-day reduced form, main specification of the plan* (and the version without user effects), outcomes on day t+1
  from the complete logs: any exposure, log(1 + exposures), log(1 + watch seconds), watch seconds (winsorized at the
  99th percentile); the same on day t−1 as placebo; the pool-video versions on the same user-days for comparison.
  Treatments: value sum and low-value count.
- *Per draw, same day, complete logs:* later exposures and watch seconds on all videos, watch seconds from the draw to
  the end of the day including the draw (substitution check), any later exposure, next exposure within 5 and 30
  minutes (a real session measure here), and the placebo (earlier exposures that day).
- Inference: user-clustered standard errors and the minimum detectable effect (2.8 × SE). No permutation test (not
  needed for a robustness analysis with about a twentieth of the users). The sample is about 800 users, so power is
  far lower than in b1; this is reported, not worked around. If an outcome has no variation it is reported as such.

## B-2. Reduced form only; the surrogate question restated (`steps/b1_return.py`, changed)

Dropped from b1: the ratio (IV) estimate of next-day activity per watch second, and the "surrogate-implied" product of
the short-run effect and the observational slope. Both read the randomized content as shifting later activity only
through watch time, which is not credible. Nothing from them is reported.
Replaced by a reduced-form tracking check across randomized content groups: for each group (five quintiles of video
value; the 38 tag groups), the effect of drawing a video of that group rather than any other on (a) watch seconds of
the draw itself, (b) later watch seconds the same day, (c) watch seconds from the draw to the end of the day including
the draw, (d) activity on pool videos the next day (any, log exposures; main specification, treatment = centred count
of the day's draws in the group). Reported: the group table; the draw-weighted correlation and slope of each later
effect on the short-run effect across groups; the number of groups whose interval excludes zero. No inference on the
cross-group slope. Statement to be made: whether content that raises the short-run metric also raises later activity.

## B-3. Substitution check (`steps/b1_return.py`, added outcome)

Per draw: watch seconds on all observed (pool) videos from the draw to the end of the day, including the draw
(winsorized at the 99th percentile), for the value and low-value treatments, with the permutation p-value. If the
effect is about the effect on the draw itself, higher-value content adds watch time; if it is about zero, it only
displaces other viewing. Its two parts were already known (see above). The complete-log version is in B-1.

## A-6. User mix (`steps/a6_user_mix.py`)

The feed-log / random gap mixes the recommender's selection of videos for users with a different mix of users and a
different exposure context (dates, position in the feed). Reported: mean watch seconds per exposure in each log; the
feed-log mean with each user weighted by the user's number of random exposures (users in both logs); the share of the
gap that remains; the same with the feed log restricted to 22 Apr-8 May; and, for tags, the relative gap and its rank
correlation with the randomized value after the same re-weighting. Only the part that survives a common user mix and
common dates is attributed to how the feed chooses videos for a user, and even that part still includes context.

## A-1b. Unseen-pool diagnostic (`steps/a1b_unseen_pool.py`)

Rule A1 failed on the final users (see `design/deviations.md`). This step, written after seeing that failure,
repeats the A1 tests after subtracting from each characteristic its mean over the videos the user had not yet seen,
and compares the same-tag share with the shift that skipping seen videos would produce. It is a diagnosis of a failed
check, not a replacement for it; the verdict of rule A1 stays "failed".

## Wording

Study A's estimand is called "exposure-level engagement value under random exposure" (watch seconds or long-view rate
per exposure). It is not a licensing value, revenue or return. Tags are anonymised ids and are not interpreted.
Study B outcomes are "activity on pool videos"; the words retention, return and churn are not used without that
qualifier. Random insertions are organic videos, not advertisements.
