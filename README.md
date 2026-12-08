# What a feed ranker learns from matters more than the model.

[![tests](https://github.com/lyz44git/feed-ranking-and-reward-design/actions/workflows/tests.yml/badge.svg)](https://github.com/lyz44git/feed-ranking-and-reward-design/actions/workflows/tests.yml)

**On 369,177 random exposures of 8,644 held-out users of a short-video app, training a ranker on random exposures
instead of the standard feed raised the long-view rate of its top picks from 12.2% to 19.3%. Changing the model moved
it by about one point.**

**[Explore the interactive version →](https://lyz44git.github.io/feed-ranking-and-reward-design/)** Change how much of each user's ranked list is shown, which
offline score picks the model, what the ranker is rewarded for, and how a learned policy gets its outcomes, and the
charts follow.

When a short-video feed ranks candidate videos for a user, which choices decide whether the ranking serves the user?

In the data studied here, the logs the ranker learns from and the outcome it is rewarded for matter more than the
model. Kuaishou replaced a share of the recommendations in its app with videos drawn at random from a pool of 7,583
and released the logs (KuaiRand; [Gao et al. 2022](https://doi.org/10.1145/3511808.3557624)). The recommender did not
choose these exposures, so users' responses to them show what a ranker would obtain by showing each user its
top-ranked candidates, with no model of how the feed chooses. The comparison is retrospective: each user's random
exposures are re-ranked, and the outcomes of the top 10% are pooled over users; it is not the value of a deployed
feed. (A long view is a play of at least 18 seconds, or of the whole video if it is shorter.)

Measured this way, the usual offline check points the wrong way. The same network trained on the standard feed scores
better on held-out standard-feed exposures (AUC 0.71 against 0.65), yet the videos it ranks highest are long-viewed
12.2% of the time against 19.3%, and over all random test exposures it predicts 3.7 times the actual rate. A reward for
the share of a video watched selects short videos and videos whose length is recorded as zero, and lowers watch time
below that of videos shown at random.

This repository examines four choices in turn: the model that predicts a user's response, the logs it learns from,
the outcome it is rewarded for, and how a new video with no viewing record can be scored from its caption. It then
asks whether a policy learned directly from the logs, by a contextual bandit or by reweighting the standard feed,
picks better videos than the supervised rankers. All data are public. Five pass-or-fail rules were set on pilot
samples that are not part of the reported results and fixed in three hashed plans before their respective final runs.
The first four were met. The fifth, a gain from a learned policy, was not: no learned policy beat the supervised
ranker. Results that did not favor the more complex method are reported alongside the rest.

**Scope.** The results are offline estimates for one app over one month in 2022. They show how a ranker's choices
change the outcomes of the videos it ranks highest among a user's randomly exposed candidates. They do not estimate
the effect of a deployed feed, in which exposures interact, or effects on later visits and retention, which the
release does not allow to be followed. What generalizes is the method: checking a ranker's offline metrics against
exposures the recommender did not choose.

<a href="https://lyz44git.github.io/feed-ranking-and-reward-design/"><img src="figures/figure1_final.png" alt="Four panels: within-user ranking accuracy by model; long-view rate of the top-ranked videos by training logs; watch time by reward; ranking accuracy for new videos scored from metadata, caption models and a language model's judgment." width="100%"></a>

**Figure 1. What changes the outcomes of a feed ranker's top picks.** *Notes:* Panels A to C are computed on the
main-feed random exposures of the 8,644 test users who have any, with 95% intervals from 500 bootstrap draws of users.
Panel A shows the share of pairs of the same user's exposures (one long-viewed, one not) that each model orders
correctly, and each model's AUC over all exposures. Panels B and C show, for each user, the exposures in the top 10%
of the user's random exposures by a model's score, and the mean outcome over them. Panel D is computed on the 2,413
test videos of section 4, none of which is in its training data, with intervals from 500 bootstrap draws of videos;
the dashed line is chance. Navy marks the result the study stands behind, grey a simple baseline, blue other models
and orange a number that misleads.

## 1. Which model is used changes the outcome by about one point.

Among models trained on random exposures, a Transformer over up to the user's last 50 events orders a user's
candidates better than gradient-boosted trees given summaries of all the user's earlier events: a within-user AUC of 0.689 against 0.684, a
difference of 0.0049 (0.0027 to 0.0071). Within-user AUC is the share of pairs of the same user's exposures, one
long-viewed and one not, that a score orders correctly; it ignores which users watch more, which a ranker cannot
change.

The gain does not come from reading the history in order. The same network without the sequence branch (the
Transformer over individual events; the history summaries are kept) does slightly better (0.690; difference −0.0013, −0.0024 to −0.0002). Histories in this release contain only the pool's videos, so a
user's recent viewing outside the pool is missing. What helps is the training loss. Without a pairwise loss over pairs
of the same user, the Transformer has the highest overall AUC of any model (0.781) and a lower within-user AUC
(−0.0079, −0.0097 to −0.0063): it learns which users watch a lot, which is most of what overall AUC rewards and none of
what a ranker can use.

The resulting policies differ little. The long-view rate of each model's top 10% ranges from 18.2% to 19.5%, against
8.5% for videos shown at random.

Events are ordered by user, time and video id, so 1,731 test targets (0.5%) have in their history an event of the same
user logged in the same millisecond. Without them the three comparisons are unchanged: +0.0051 (0.0029 to 0.0073)
against the trees, −0.0013 (−0.0023 to −0.0002) against the network without the sequence branch, and +0.0080 (0.0064 to
0.0098) for the within-user loss ([`out/final/sensitivity.json`](out/final/sensitivity.json)).

<details><summary>All models</summary>

| Model, trained on random exposures, label long view | Overall AUC | Within-user AUC (95% CI) | Long view, top 10% |
|---|---|---|---|
| LightGBM, no history | 0.677 | 0.677 (0.668 to 0.685) | 19.2% |
| LightGBM, history summaries | 0.753 | 0.684 (0.676 to 0.692) | 18.7% |
| Network without the Transformer | 0.738 | 0.690 (0.681 to 0.699) | 19.5% |
| Transformer, label loss only | 0.781 | 0.681 (0.673 to 0.689) | 18.2% |
| Transformer with the within-user loss | 0.757 | 0.689 (0.680 to 0.698) | 19.3% |

</details>

<sub><b>Methods.</b> LightGBM with and without history summaries (counts and rates of the user's earlier events, overall and in the candidate's category). A PyTorch network with embeddings of the video, its category and length, the user's features and the same summaries, and a two-layer Transformer encoder over the last 50 events, each with what the user did on it, with the candidate as the last token. Trained on the label's loss plus a pairwise logistic loss over pairs of the same user; three seeds, the epoch with the lowest validation loss kept. Users split 50/10/40 into train, validation and test; 470,538 random exposures of the train users.</sub>

## 2. Trained on the standard feed, the ranker looks better offline and recommends worse.

Trained on random exposures, the ranker's top picks are long-viewed 19.3% of the time (18.6% to 20.0%). The same
network trained on the train users' standard-feed exposures, the logs a team normally has, reaches 12.2% (11.7% to
12.8%): 7.1 points less (6.7 to 7.6), and 3.7 seconds less watch time per exposure (3.4 to 4.0).

The usual offline check prefers the worse ranker. Scored on held-out standard-feed exposures, the model trained on
the standard feed wins by 0.06 of AUC (0.713 against 0.655). It has learned which of the feed's own choices users
watch, not which videos a user would watch among those the feed did not choose. On random exposures the order
reverses on the same metric (AUC 0.679 against 0.757), its within-user AUC is 0.571 against 0.689, and its mean
prediction over all random test exposures is 3.7 times the observed rate (31.8% against 8.5%). A team that chose between
the two on its usual offline metric would ship the worse ranker.

<sub><b>Methods.</b> The network of section 1, trained once on 470,538 random and once on 419,032 standard-feed exposures of the same train users. Policy value: for each test user, the top 10% of the user's random exposures by score (at least one), and the mean outcome over all selected exposures, pooled over users. Standard-feed exposures are long-viewed about four times as often as random ones (33.7% and 31.3% in the two periods of the full release, 37.9% for the final test users' main feed, against 8.5%), which is the selection the feed makes.</sub>

<a href="https://lyz44git.github.io/feed-ranking-and-reward-design/#logs"><img src="figures/figure2_final.png" alt="Two panels: long-view rate of the videos shown against the share of each user's ranked list shown, for several models and for the network trained on the standard feed; predicted against observed long-view rate by tenth of prediction for the two training logs." width="100%"></a>

**Figure 2. The training logs, at every list length.** *Notes:* A, long-view rate of the videos each user would be shown when the ranker shows the top 1% to 100% of the user's random exposures; the shaded gap is the difference the training logs make for the same Transformer; the thin lines are other models trained on random exposures. B, mean predicted against observed long-view rate in tenths of each ranker's prediction on random exposures; the dashed line is perfect calibration.

<a name="3-rewarded-for-the-share-of-a-video-watched-the-ranker-picks-9-second-videos"></a>

## 3. Rewarded for the share of a video watched, the ranker games video length.

Rewarded for seconds watched, the ranker's picks are watched for 12.6 seconds per exposure, 7.8 seconds longer
(7.4 to 8.2) than when it is rewarded for the share of the video watched (4.8 seconds).

The share-watched reward is gamed by video length. The share watched is play time over the recorded length, capped
at one, so a video whose length is recorded as zero (3.1% of random exposures) counts as fully watched. The reward
raises the share watched from 16%, for videos shown at random, to 57%; 31% of its picks are such videos, against none
for the long-view reward and almost none for the watch-time reward, and the mean recorded length of its picks is 9
seconds. Its picks are watched 2.2 seconds less than a random video (2.0 to 2.3). The metric it optimizes rises while
the time users spend falls.

The finding does not rest on the zero-length videos. Re-ranking each user's videos that have a recorded length, with
the same scores, the share-watched reward's picks are 13.5 seconds long on average and are watched for 36% of their
length against 13% at random, and still 1.6 seconds less than the same number of those videos drawn at random (−1.58,
−1.70 to −1.45) ([`out/final/sensitivity.json`](out/final/sensitivity.json)).

The watch-time and long-view rewards trade off rather than dominate. The watch-time reward gives the most seconds,
from videos of 110 seconds, and fewer long views than the long-view reward (16.9% against 19.3%). Likes and dislikes
are rare (about 6 and 1 per 1,000 exposures) and move little under any reward.

<sub><b>Methods.</b> The network of section 1 trained on random exposures with three labels: the share of the video watched (watch time over length, capped at one), long view, and the log of seconds watched. Each policy shows each user the top 10% of the user's random exposures by its score; "shown at random" shows the same number drawn at random.</sub>

<a href="https://lyz44git.github.io/feed-ranking-and-reward-design/#reward"><img src="figures/figure3_final.png" alt="Two panels: distribution of video length in each user's top 10% under three rewards and at random; seconds watched against long-view rate for each reward as the list grows from 1% to 100%." width="100%"></a>

**Figure 3. What each reward puts at the top of the list.** *Notes:* A, share of the videos in each user's top 10% by recorded length, for the three rewards ("none": recorded as zero; no video has a recorded length between 0 and 5 seconds); the dotted line is videos shown at random. B, seconds watched and long-view rate of the videos shown as the list grows from the top 1% to all of a user's random exposures; large dots mark the top 10%.

## 4. For a new video, a language model's judgment of its caption is close to chance.

A new video has no viewing record. A platform knows its length, category, upload type and caption. Scored on the
377,132 random exposures of 2,413 test videos to 26,857 users, a tree model on that metadata orders a user's new
candidates with a within-user AUC of 0.622 (0.614 to 0.631). Qwen2.5-7B-Instruct, asked whether a typical user would
watch the video for 18 seconds given its length and caption (yes or no), reaches 0.504 (0.493 to 0.514), close to chance and 0.118
below the metadata model (0.103 to 0.133). It answers yes for 42% of videos, and its answers have a correlation of
0.03 with the videos' long-view rates; asking it for a rating from 0 to 9 instead gives 0.523. A language model's
opinion of a caption is not a measure of what users watch, and random exposures show this before such an opinion is
used as a label or a reward.

The caption itself carries a little information. Adding 32 components of a small language model's embedding of the length and
caption to the metadata raises the within-user AUC by 0.0065 (0.0013 to 0.0124), about a tenth of the gap between metadata and a
video's long-view rate among its other viewers (0.695), which is available only once the video has been shown.

Fine-tuning that model did not help with 3,000 training videos. With its last four blocks fine-tuned on each video's
long views out of its exposures, Qwen2.5-0.5B never had a validation loss below that of the metadata model it starts
from, in any of three seeds; the kept model is therefore the metadata model. The same happened on the pilot with
every setting tried.

<details><summary>All scores</summary>

| Score of a new video | Within-user AUC (95% CI) | Correlation with the video's long-view rate |
|---|---|---|
| Metadata (LightGBM) | 0.622 (0.614 to 0.631) | 0.49 |
| Metadata + length-and-caption embedding (Qwen2.5-0.5B, 32 components) | 0.628 (0.620 to 0.638) | 0.53 |
| Metadata + fine-tuned Qwen2.5-0.5B | 0.622 (0.614 to 0.631) | 0.49 |
| Qwen2.5-7B-Instruct, yes or no | 0.504 (0.493 to 0.514) | 0.03 |
| Qwen2.5-7B-Instruct, rating from 0 to 9 | 0.523 (0.513 to 0.535) | 0.15 |
| Reference, not cold start: rate among the video's other viewers | 0.695 (0.688 to 0.703) | |

</details>

<sub><b>Methods.</b> Videos split 50/10/40 into train (3,016), validation (603) and test (2,413); each video's label is its long-view rate over its main-feed random exposures. Metadata: LightGBM with a cross-entropy loss on the rate, weighted by exposures, on length, category, ad flag, age, music type, aspect ratio, upload type and caption length. Caption models read "length in seconds, then caption", with account mentions removed. The fine-tuned model adds its output to the metadata model's out-of-fold logit, so it learns what the text adds, with a binomial loss on each video's counts. The judge is scored by the log-odds of "yes" against "no", with no training. Intervals from 500 bootstrap draws of test videos.</sub>

<a href="https://lyz44git.github.io/feed-ranking-and-reward-design/#cold"><img src="figures/figure4_final.png" alt="Three panels: observed long-view rate of each test video against its score percentile under the metadata model and under the language-model judge; long-view rate by tenth of four scores." width="100%"></a>

**Figure 4. New videos, sorted by each score.** *Notes:* A and B, each dot is one of the 2,413 test videos, placed by its score percentile and its observed long-view rate (square-root scale), sized by its number of random exposures; the line joins the exposure-weighted rate of each tenth. C, the same rate by tenth for four scores; the dashed line is the overall rate.

## 5. A policy learned from the logs does not beat the supervised ranker.

Sections 1 to 3 compare supervised models of the outcome. A recommendation policy can also be learned directly from
logged exposures: by a contextual bandit, which learns from the outcomes of the videos it chooses to show, or by
correcting the standard feed's log for the feed's own choices. On the same test exposures, neither picks better videos
than the Transformer of section 1, whose top picks are long-viewed 19.3% of the time. The rule fixed before the run
asked for a gain from any one of three named policies: LinUCB, LinUCB's model fitted to every outcome, and the doubly
robust policy from the standard feed. All three fall below the Transformer, as they did on the pilot. They fall short
for different reasons: the bandits see a tenth of the outcomes, and the standard feed lacks the exposures that weights
would have to stand in for.

With every outcome in hand, the bandit's model is one more supervised ranker. LinUCB's model is a linear regression
with one intercept per video. Fitted to all 470,538 outcomes of the train users' random exposures, it reaches 19.0%,
0.3 points below the Transformer (0.1 to 0.5) and inside the range of section 1's models (18.2% to 19.5%). Random
exposure has already done the exploring, and a bandit has nothing left to choose.

A bandit that must earn its outcomes sees a tenth of them. Run over the train users in 20 cohorts, showing each user
the top 10% of the user's random exposures and seeing only those outcomes, LinUCB sees 46,921 outcomes. Its learned
policy reaches 15.7%, 3.6 points below the Transformer (3.3 to 3.9), with 9.8 seconds watched against 12.1. The gap is
the number of outcomes, not the method: trained on as many exposures shown at random, the Transformer reaches 15.0%,
0.7 points below LinUCB (0.5 to 0.9). Thompson sampling reaches 15.7%, and the same model with no exploration 15.6%.
Choosing which outcomes to see is worth 0.9 points (0.7 to 1.1) over fitting the same model to as many exposures shown
at random (14.9%); the exploration bonus accounts for 0.15 points of that (0.01 to 0.27). With trees it does not help:
epsilon-greedy reaches 14.3%, against 14.6% for trees fitted after random showing. What the bandit buys is the
exposures themselves. While it learns, the videos LinUCB shows are long-viewed 14.0% of the time, against 8.6% for
videos shown at random to the same users.

Weights do not turn the standard feed into random exposures. A model that tells the feed's exposures from uniform
draws of the pool for the same user and moment separates them with an AUC of 0.91, and 35% of the draws are videos
the feed would show that user less than a twentieth as often as chance. The feed never shows 8.4% of the pool to the
train users at all. Clipped at 20, the inverse-propensity
weights leave an effective sample of 11% of the 419,032 exposures. Trees fitted to the standard feed with these
weights pick worse videos than the same trees without them: 10.0% with inverse-propensity weights and 10.8% with the
doubly robust correction, against 11.6% unweighted and 18.7% for the same trees on random exposures. The doubly robust
policy is 8.5 points below the Transformer (8.1 to 9.0). Heavier weights do worse (9.8% and 9.7% at a clip of 100).

Random exposures show why. Videos shown at random are long-viewed 8.5% of the time. Estimated from the same users'
standard feed, that rate is 35.4% as logged, 30.9% with self-normalized weights and 31.6% doubly robust. At best the
weights remove the selection that the released features record. The feed chose on more than those, so what a user watches among the
feed's choices says little about what the user would watch among videos the feed did not choose. The usual offline
check of section 2 still prefers the worse ranker when weighted (AUC 0.691 against 0.643).

Three choices in the weighting could each have produced this, and checks run after the plan find that none did
([`out/final/step7_checks.json`](out/final/step7_checks.json)). The propensity model had stopped at its limit of 2,000
trees, still improving on the validation users. Without the limit it stops between 2,785 and 3,621 trees, and the two
policies stay at 10.0% and 10.8%. Among a video's exposures the model counted the train user's own, so a rarely shown
video looked likelier for a train user than for a test user: the test users' weights averaged 8.1 before clipping,
where calibrated weights average 1. Counted among other users only, they average 1.4, and the policies reach 10.2% and
10.7%. The doubly robust regression of the plan applies only part of its correction. Fitted to logged exposures and
draws together, it moves the prediction towards the outcome by the fraction u/(u + p), where p is the feed's
propensity for the video and u the uniform one, so least where the feed shows a video most. Trees fitted to the doubly
robust loss itself reach 10.5% with the planned weights and 11.0% with the other two changes. In every variant the
weighted trees stay below the unweighted ones (11.6%), and the standard feed's estimate of the random rate stays
between 30.8% and 31.6%.

These results are narrower than the question. The bandits are simulated on cohorts of users, choose among each user's
randomly exposed videos rather than the pool, and stop after one pass; a bandit run for longer sees more outcomes.
The history behind an exposure is the logged one, which includes the outcomes of exposures the bandit did not show.
One outcome model and one draw per logged exposure were tried.
Every policy maximizes the outcome of one exposure, because the release does not allow a session to be followed;
policy-gradient methods and policies that plan over several exposures were not tried.

<details><summary>All policies</summary>

| Policy | Outcomes it learns from | Long view, top 10% (95% CI) | Seconds watched |
|---|---|---|---|
| Transformer of section 1 | 470,538 random exposures | 19.3% (18.6% to 20.0%) | 12.1 |
| Linear model of LinUCB, every outcome | 470,538 random exposures | 19.0% (18.3% to 19.7%) | 11.6 |
| Trees of section 1 | 470,538 random exposures | 18.7% (18.0% to 19.4%) | 11.7 |
| LinUCB | 46,921 it chose to show | 15.7% (15.2% to 16.2%) | 9.8 |
| Thompson sampling | 46,921 it chose to show | 15.7% (15.1% to 16.3%) | 10.0 |
| Linear model, no exploration | 46,921 it chose to show | 15.6% (15.0% to 16.1%) | 9.5 |
| Linear model after random showing | 46,921 shown at random | 14.9% (14.3% to 15.4%) | 9.8 |
| Transformer, as many outcomes (check) | 46,921 shown at random | 15.0% (14.5% to 15.5%) | 10.2 |
| Epsilon-greedy trees | 46,921 it chose to show | 14.3% (13.8% to 14.8%) | 9.8 |
| Trees, no exploration | 46,921 it chose to show | 13.9% (13.5% to 14.4%) | 9.7 |
| Trees after random showing | 46,921 shown at random | 14.6% (14.1% to 15.1%) | 9.8 |
| Trees, standard feed, unweighted | 419,032 standard-feed exposures | 11.6% (11.1% to 12.2%) | 8.4 |
| Trees, standard feed, inverse propensity | 419,032 standard-feed exposures | 10.0% (9.5% to 10.5%) | 8.0 |
| Trees, standard feed, doubly robust | 419,032 standard-feed exposures | 10.8% (10.3% to 11.4%) | 8.2 |
| Trees, standard feed, doubly robust loss (check) | 419,032 standard-feed exposures | 10.5% (10.0% to 11.0%) | 8.1 |
| Shown at random | | 8.5% (8.3% to 8.8%) | 7.0 |

Rows marked (check) were run after the plan and are not part of its rule.

</details>

<sub><b>Methods.</b> Every policy is scored as in sections 2 and 3, on the same test exposures; each random exposure has the same propensity, so the replay estimate needs no weights. Bandits: the train users arrive in 20 cohorts in random order; the bandit shows each user the top 10% of the user's random exposures, sees those outcomes only, and is updated after each cohort; the first cohort is shown at random; five seeds, values averaged. LinUCB ([Li et al. 2010](https://arxiv.org/abs/1003.0146), hybrid model) ranks by the prediction plus 0.3 times its confidence width; Thompson sampling draws from the posterior with its standard deviation scaled by 0.1; epsilon is 0.1; after the last cohort each bandit ranks by its prediction alone. Standard feed: each logged exposure is paired with one video drawn uniformly from the pool for the same user and moment, and LightGBM classifies logged against drawn, cross-fitted in five folds of users; the weight is the inverse odds, clipped at 20. The doubly robust policy regresses on the outcome model's prediction for the draws and on prediction + weight × (outcome − prediction) for the logged exposures. Settings were chosen on the pilot users. Intervals from 500 bootstrap draws of test users, with the pool of videos held fixed; differences are computed before rounding. Checks run after the plan ([`steps/s8_checks.py`](steps/s8_checks.py)): the Transformer of section 1 trained on the exposures shown at random in each of the five runs, with the epoch chosen on the validation users' random exposures as in section 1; the propensity model with a limit of 50,000 trees, and with each video's exposures counted outside the exposure's own fold of users; trees that minimize the doubly robust estimate of the squared error on uniform draws, whose validation loss is noisy enough that they stop after 4 to 8 trees. In 20 groups by predicted probability, the propensity model's prediction is within 1.5 points of the share logged, for train users out of fold and for test users, in every variant. All numbers are in [`out/final/step7.json`](out/final/step7.json) and, for the checks, [`out/final/step7_checks.json`](out/final/step7_checks.json).</sub>

<a href="https://lyz44git.github.io/feed-ranking-and-reward-design/#policy"><img src="figures/figure5_final.png" alt="Three panels: long-view rate of the top-ranked videos for the supervised ranker, the bandits and the policies learned from the standard feed; the bandits' long-view rate against the number of outcomes seen; the long-view rate of videos shown at random as estimated from random exposures and from the standard feed with and without weights." width="100%"></a>

**Figure 5. Policies learned from the logs, on the test exposures of sections 1 to 3.** *Notes:* A, long-view rate of the top 10% of each test user's random exposures under each policy, with 95% intervals from 500 bootstrap draws of users. B, the same rate for each bandit's learned policy after 1, 2, 3, 5, 7, 10, 15 and 20 cohorts, against the number of outcomes it has seen, averaged over five seeds; solid lines use the linear model and dashed lines the trees. C, the long-view rate of videos shown at random: observed on the test users' random exposures, and estimated from the same users' standard feed as logged, with self-normalized inverse-propensity weights and with the doubly robust estimator.

## 6. Published research reports the same pattern.

- **Logged feedback is not a random sample.** Treating recommendations as treatments, feedback observed under a
  recommender gives biased estimates for the items it did not show
  ([Schnabel et al. 2016](https://arxiv.org/abs/1602.05352)). KuaiRand was released to allow unbiased evaluation with
  randomly exposed videos ([Gao et al. 2022](https://doi.org/10.1145/3511808.3557624)); section 2 measures the size of
  the bias for one ranker.
- **Watch time over clicks.** YouTube's recommender ranks by expected watch time rather than by the probability of a
  click, because clicks favor videos that users do not finish
  ([Covington, Adams, and Sargin 2016](https://doi.org/10.1145/2959100.2959190)). Section 3 finds the converse for a
  share-watched reward, which favors videos that are short.
- **Sequence models.** Self-attention over a user's sequence of actions is the basis of recent sequential and
  generative recommenders ([Kang and McAuley 2018](https://arxiv.org/abs/1808.09781);
  [Zhai et al. 2024](https://arxiv.org/abs/2402.17152)), trained on long, complete histories. With histories restricted
  to a pool of 7,583 videos, section 1 finds no gain from the order of the history.
- **Simple baselines.** Several neural recommenders did not beat well-tuned simple baselines when re-run
  ([Ferrari Dacrema, Cremonesi, and Jannach 2019](https://doi.org/10.1145/3298689.3347058)). Here the network beat the
  trees, and the gain came from its loss, not its architecture.
- **Reward hacking.** An agent that optimizes a proxy can raise the proxy while lowering the objective
  ([Amodei et al. 2016](https://arxiv.org/abs/1606.06565)), as the share-watched reward does in section 3.
- **Language models as judges.** Strong language models agree with human preferences on chat answers about as often
  as humans agree with each other ([Zheng et al. 2023](https://arxiv.org/abs/2306.05685)). Predicting what other people
  will watch is a different task, and section 4 finds that a 7-billion-parameter model's judgment does not predict it.
- **Bandits and randomized logs.** LinUCB was proposed and evaluated on news recommendations served uniformly at
  random, where replaying the log gives an unbiased estimate of a policy's value
  ([Li et al. 2010](https://arxiv.org/abs/1003.0146), [2011](https://arxiv.org/abs/1003.5956)); Thompson sampling uses
  the same linear model ([Agrawal and Goyal 2013](https://arxiv.org/abs/1209.3352)). Section 5 runs both on KuaiRand's
  random exposures.
- **Off-policy correction.** Inverse-propensity and doubly robust estimators correct a log for the policy that
  produced it when that policy's propensities are known or can be modelled
  ([Dudík, Langford, and Li 2011](https://arxiv.org/abs/1103.4601)); YouTube's policy-gradient recommender corrects for
  its logging policy with an estimated propensity
  ([Chen et al. 2019](https://arxiv.org/abs/1812.02353)). Section 5 finds that propensities estimated from the released
  features do not make the standard feed resemble random exposures.

## Design

The analysis plan for sections 1 to 3, [`design/analysis_plan.md`](design/analysis_plan.md), was fixed before any
model was run on the final users. The settings and the three thresholds were chosen on the **pilot users** (user ids
divisible by five; 5,457 users), whose scripts, log and results are kept in [`pilot/`](pilot) and
[`out/pilot/results.json`](out/pilot/results.json). The final users, the other 21,828, are split by user into train
(10,914), validation (2,182) and test (8,732, of whom 8,644 have random exposures in the main feed). Examples are
exposures in the main feed, where 99% of random exposures happen; the history of an exposure is the same user's
earlier events of either kind, with a median of 86 events at the test exposures.

Section 4 was planned after sections 1 to 3 had been run, in its own plan,
[`design/analysis_plan_step4.md`](design/analysis_plan_step4.md). Its pilot is the videos with ids divisible by five;
the pilot's two runs, in which no fine-tuning setting lowered the validation loss and the judge showed no signal, are
in [`pilot/`](pilot) and [`out/pilot/`](out/pilot).

Section 5 was planned after sections 1 to 4, in a third plan,
[`design/analysis_plan_step7.md`](design/analysis_plan_step7.md) (scripts 5 and 6 are the summaries behind the figures
and the sensitivity checks). Its pilot is the pilot users of sections 1 to 3; the settings of the bandits were chosen
there ([`pilot/pilot_s7.py`](pilot/pilot_s7.py), [`out/pilot/step7.json`](out/pilot/step7.json)), and the pilot did not
meet the rule either. The checks of section 5 ([`steps/s8_checks.py`](steps/s8_checks.py)) were run after its results;
the plan names none of them, and they change none of its numbers. The SHA-256 of the three plans, with the time each
was recorded, is in [`logs/plan_hash.txt`](logs/plan_hash.txt).

## Data sources and terms

Data are not included in this repository.

| Data | Used in | Terms |
|---|---|---|
| KuaiRand-Pure ([Gao et al. 2022](https://doi.org/10.1145/3511808.3557624)), [Zenodo 10439422](https://zenodo.org/records/10439422): logs of 27,285 users from 8 April to 8 May 2022 on a pool of 7,583 videos, with 1,186,059 random exposures from 22 April | 1 to 5 | CC BY 4.0. |
| KuaiRand video captions, [Zenodo 18159199](https://zenodo.org/records/18159199) (`kuairand_video_captions.csv`); 98% of pool videos have an entry | 4 | CC BY 4.0. |
| Qwen2.5-0.5B and Qwen2.5-7B-Instruct, from Hugging Face | 4 | Apache 2.0. |

| Log | Exposures | Users | Long view | Seconds watched |
|---|---|---|---|---|
| Standard feed, 8–21 April | 1,141,112 | 26,210 | 33.7% | 23.3 |
| Standard feed, 22 April–8 May | 295,497 | 25,877 | 31.3% | 21.5 |
| Random exposures, 22 April–8 May | 1,186,059 | 27,285 | 8.5% | 6.9 |

**Use.** This is a non-commercial research project. The data and all derived outputs in this repository are used for
research only.

## Repository layout

```
design/      analysis plans, each hashed before its run on the final data
pilot/       the exploratory scripts and logs that chose the settings and thresholds
src/kr/      data preparation, the network, unbiased evaluation, the caption models' data and evaluation, the bandits
             and the weights of section 5
steps/       one script per stage, in run order; results in out/<sample>/
out/         results.json (sections 1 to 3), step4.json (section 4), explorer.json (curves behind Figures 2 to 4),
             sensitivity.json (zero-length videos, same-millisecond events), step7.json (section 5) and
             step7_checks.json (the checks of section 5)
figures/     Figures 1 to 5, drawn from the result files
docs/        interactive figures (GitHub Pages); build_data.py reads every number from the result files
logs/        run logs and the SHA-256 of the plans
tests/       unit tests (no data needed)
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Download `KuaiRand-Pure.tar.gz` and `kuairand_video_captions.csv` from the Zenodo records above, then run:

```bash
python steps/s1_baselines.py <KuaiRand-Pure/data> --sample final
python steps/s123_networks.py <KuaiRand-Pure/data> --sample final
python steps/s_summary.py <KuaiRand-Pure/data> --sample final
python steps/s4_extract_captions.py <kuairand_video_captions.csv> <KuaiRand-Pure/data> pool_captions.parquet
python steps/s4_captions.py <KuaiRand-Pure/data> pool_captions.parquet --sample final
python steps/s5_explorer_data.py <KuaiRand-Pure/data> pool_captions.parquet --sample final
python steps/s6_sensitivity.py <KuaiRand-Pure/data> --sample final
python steps/s7_policies.py <KuaiRand-Pure/data> --sample final
python steps/s8_checks.py <KuaiRand-Pure/data> --sample final
python steps/s_figures.py --sample final
python docs/build_data.py
```

`--sample pilot` runs the same steps on the pilot. Tested with Python 3.13 on macOS (Apple M3 Ultra, PyTorch MPS).
The networks of sections 1 to 3 take about 30 minutes on the final users, section 4, which loads both language
models from Hugging Face, about 25 minutes, section 5 about 15 minutes and its checks about 25.

## Tests

```bash
pytest -q
```

The tests need none of the data. They check that the splits of users and of videos are deterministic and keep their
shares, and that pilot and final samples do not overlap; that a history reads only the same user's earlier events and
that no history summary uses the current or a later outcome; that within-user AUC equals the usual AUC for one user,
ignores shifts in a user's scores, gives ties half credit, and gives the same value with weights as with repeated
rows; that a policy picks each user's top share, and the list-length curves behind Figures 2 and 3 pick the same
videos; that a video with a recorded length of zero counts as fully watched, and that events of the same user logged in
the same millisecond are flagged; and that captions lose account mentions but keep hashtags. For section 5 they check
that the bandits' linear model equals a ridge regression with one intercept per video, that its confidence bound and
its Thompson draws centre on the prediction, that a bandit reads only the outcomes of the exposures it showed, that
the features of a substituted video use only the user's earlier events, the weights and the doubly robust target, that
the doubly robust loss recovers the outcome where the planned regression shrinks its correction, and that every number
in section 5 equals the value in [`out/final/step7.json`](out/final/step7.json),
[`out/final/step7_checks.json`](out/final/step7_checks.json) or [`out/final/results.json`](out/final/results.json). They run on every push (see the badge above).

## License

Code is released under the MIT License (see `LICENSE`). The datasets and models keep their own terms, listed above.

## Notes

Developed with an AI-assisted coding workflow. The research questions, analysis plans and interpretation of results
were led by the author. All results are reproducible from the scripts and public data referenced above.
