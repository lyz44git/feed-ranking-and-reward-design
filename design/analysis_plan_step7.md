# Analysis plan, step 7: policies learned from logged exposures

Written on 2026-12-07, after the pilot of step 7 and before step 7 was run on the final users. It adds a step to
[`analysis_plan.md`](analysis_plan.md) and changes nothing in steps 1 to 4. (Scripts 5 and 6 are the summaries behind
the figures and the sensitivity checks; they have no plan.) The SHA-256 of this file is in `logs/plan_hash.txt`.

## What was known when this was written

- Steps 1 to 4 on the final users and videos, and the saved test scores of the rankers of steps 1 and 2.
- Every result of step 7 on the **pilot users** (user_id divisible by 5): the first run in
  `pilot/s7_pilot_first_run.log`; the settings tried in `pilot/pilot_s7.py`, `pilot/pilot_s7.log` and
  `out/pilot/pilot_s7.json`; the run with the settings below in `logs/s7_pilot.log` and `out/pilot/step7.json`.
- Nothing of step 7 computed on the final users.

## Question

Steps 1 to 3 found that what a ranker is trained on and rewarded for matters more than the model. Every ranker there
is a supervised model of the outcome. Does a recommendation policy learned directly from logged exposures, a
contextual bandit on the random exposures or an off-policy correction of the standard feed, pick better videos than
those supervised rankers?

## Data and split

The final users and the split of `analysis_plan.md`: by user, seed 20261124, train 50%, validation 10%, test 40%;
exposures in the main feed. Every policy is scored on the test users' random exposures, the test set of steps 1 to 3,
and no test user's outcome enters any fit. Seed of step 7: 20261207.

## Evaluation

- **Policy value**, as in steps 2 and 3: for each test user, the exposures in the top 10% of the user's random
  exposures by the policy's score (at least one); the mean outcome over them, pooled over users. A random exposure is
  a uniform draw from the pool, so every exposure has the same propensity and the inverse-propensity estimate of this
  value is the unweighted mean; the evaluation has no weights to diagnose.
- **Outcomes:** long view (primary) and seconds watched.
- **Intervals:** 95%, from 500 bootstrap draws of test users; differences between two policies use the same draws.
  A policy with random elements is run with five seeds and its per-user sums are averaged over seeds.

## Policies

**A. Supervised rankers of step 1**, from their saved scores: trees without history, trees with history summaries, the
network without the Transformer, and the Transformer with the within-user loss. The Transformer is the reference: it
is the ranker of sections 1 to 3.

**B. Contextual bandits on the train users' random exposures.** The train users arrive in 20 cohorts of equal size,
in random order. For each user the bandit ranks the user's random exposures and shows the top 10% (at least one), as
in the evaluation. It sees the outcome (long view) of the exposures it showed and of no other, and is updated after
each cohort. The first cohort is shown at random. After the last cohort the bandit ranks the test users' random
exposures by its predicted reward, without its exploration rule.

- **LinUCB** (Li et al. 2010, the hybrid model): a ridge regression of the long view on 78 features shared by all
  videos (the video's length group, category, age and ad flag; the hour; the user's history summaries of step 1;
  products of the user's earlier long-view rate and play time with the video's length) plus one intercept per video.
  It ranks by the prediction plus 0.3 times the confidence width of Li et al., √(x′A⁻¹x). Ridge penalty 1 on the
  shared coefficients and 5 on a video's intercept.
- **Thompson sampling** on the same model: one draw of the shared coefficients per user and one of the video's
  intercept per exposure, from the posterior with its standard deviation scaled by 0.1.
- **Epsilon-greedy trees:** the trees with history summaries of step 1, refitted after each cohort on the outcomes seen
  so far (the video's rate from those outcomes; early stopping on one fifth of the users seen). Each slot of a user's
  list is filled at random with probability 0.1.
- **Controls with the same number of outcomes:** each model without exploration (greedy), and each model fitted after
  the same number of exposures were shown at random.
- **Reference:** the linear model of LinUCB fitted to every outcome of the train users' random exposures.

The width 0.3, the scale 0.1, epsilon 0.1 and the penalty 5 were chosen on the pilot among the values in
`pilot/pilot_s7.py`; the differences between settings were within the spread across seeds.

**C. Off-policy learning on the train users' standard-feed exposures**, the logs of step 2.

- **Propensity model.** For each logged exposure one video is drawn uniformly from the pool and paired with the same
  user and moment. LightGBM classifies logged exposures against the draws on the features of the trees of step 1
  (computed for the drawn video), with the video's rate and its number of exposures taken from the train users'
  standard feed. The odds of "logged" estimate the feed's propensity for the video times the size of the pool. The
  weight of a logged exposure is the inverse odds, clipped at 20. Fitted on four fifths of the train users and
  predicted on the fifth, in turn; early stopping on the validation users.
- **Unweighted:** the trees with history summaries, label long view, fitted to the logged exposures.
- **Inverse propensity:** the same, each exposure weighted by its clipped weight.
- **Doubly robust:** an outcome model (the unweighted trees, cross-fitted in the same folds) predicts the long view of
  each logged exposure and of each draw. The policy's model is a regression on the draws, with the outcome model's
  prediction as target, and on the logged exposures, with target prediction + weight × (outcome − prediction).
- **Weight diagnostics:** mean, quantiles and maximum before clipping; the share clipped; the effective sample size,
  (Σw)² / Σw², as a share of the exposures, before and after clipping and at clips 5 to 100; the share of uniform draws
  whose weight would exceed the clip; the share of the pool never shown to the train users by the feed.
- **Check of the weights against the random exposures.** The long-view rate and seconds watched of videos shown at
  random are known from the test users' random exposures. They are estimated from the same users' standard feed (from
  the first random exposure on) with the weights (inverse propensity, self-normalized, and doubly robust) and compared.

## Rule

*Rule 5:* a learned policy is a **gain** if the long-view rate of its top 10% exceeds the Transformer's, with the
interval of the difference above zero. The rule is applied to three policies named here: LinUCB, the linear model of
LinUCB fitted to every outcome, and the doubly robust policy from the standard feed. It is met if at least one of the
three is a gain. **No gain** is every interval including zero or lying below it; a policy whose interval lies below
zero is reported as a loss.

Pilot (Transformer 16.8%): LinUCB −3.2 points (−3.9 to −2.7); the linear model with every outcome −0.2 points (−0.7
to +0.2); doubly robust −7.6 points (−8.6 to −6.7). On the pilot the rule is not met, and this plan expects no gain.
The final users are four times as many.

Reported without a rule:

- Every policy's long-view rate and seconds watched, and its difference from the Transformer.
- Bandits: the outcomes seen (pilot: 11,834 of 118,674); the long-view rate of the exposures shown while learning
  (pilot: LinUCB 12.4%, at random 8.7%); the value of the learned policy after cohorts 1, 2, 3, 5, 7, 10, 15 and 20;
  each seed; the value with the exploration rule left on.
- Whether choosing which outcomes to see beats seeing the same number at random: LinUCB and Thompson sampling against
  the linear model fitted after random showing (pilot: +0.7 points, +0.3 to +1.1, for each); epsilon-greedy trees
  against the trees fitted after random showing (pilot: −0.1 points, −0.4 to +0.3).
- The linear model with every outcome, ranked by its upper confidence bound and by Thompson draws.
- Standard feed: inverse propensity and doubly robust against unweighted (pilot: −1.3 points, −1.7 to −0.8, for
  each); the two policies at clips 5 and 100; the trees of step 1 against the unweighted trees on the standard feed,
  which repeats step 2 for trees.
- The check of the weights (pilot, long-view rate of videos shown at random: 8.5% on random exposures; from the
  standard feed 29.1% self-normalized, 30.2% doubly robust, 35.6% as logged), and the weight diagnostics (pilot:
  effective sample 12% of the exposures after clipping).
- The usual offline check of step 2, AUC on the test users' standard feed, with the weights.

## What this cannot show

- The bandits meet cohorts of users, not days, and choose among a user's randomly exposed videos, not from the pool.
  The context of an exposure is the logged history, which includes the outcomes of exposures the bandit did not show;
  a bandit that had shown its picks would have changed later histories.
- One share shown (10%) and 20 cohorts. A bandit run for longer sees more outcomes.
- The weights correct for selection on the features in the release. The feed chose with signals that are not in it,
  among them the user's viewing outside the pool. One propensity model, one outcome model, one draw per exposure.
- Every policy maximizes the outcome of one exposure. The release does not allow a session to be followed, so
  policies that plan over several exposures are not tried; nor are policy-gradient methods.
- One app, one month.
