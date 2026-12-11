# Deviations from the analysis plan

Listed in the order they arose. The plan (`analysis_plan.md`) was not edited after it was hashed; additions are in
`analysis_plan_addendum.md`, hashed before the corresponding final-user runs (`logs/plan_hash.txt`).

## Choices made on the pilot that differ from the original brief (before the plan was fixed; not deviations from the plan)

1. **Video value in Study B is measured on other user folds, not leave-one-user-out.** Both keep the user's own
   behaviour out of the value. Leave-fold-out makes the value the same function of the video for every user in a
   fold, so videos can be permuted across draws within date × fold exactly. Leave-one-user-out is reported as a
   sensitivity (`out/final/b1_return_leave_one_out.json`).
2. **Video-level intervals in Study A are a delete-one-group jackknife over users, not a bootstrap.** On the pilot the
   percentile bootstrap intervals for correlations and overlaps between noisy video-level estimates did not contain
   the point estimates (a resample is noisier than the sample). Group-level means and the reallocation value given a
   ranking keep the user-clustered bootstrap.
3. **Per-draw design for same-day outcomes.** The brief conditions on the day's draw count; for same-day outcomes the
   count is itself affected by what was drawn earlier in the day, so each draw is analysed on its own, with outcomes
   after its timestamp.
4. **Random draws skip videos the user has already seen** (found on the pilot). Draw value in Study B is centred on
   its expectation over the user's unseen videos; a version without this is reported.

## Deviations after the plan was fixed

5. **Pilot figures quoted in the plan came from shorter pilot runs** (100-200 permutations or bootstrap draws). The
   pilot was rerun with the final settings after the plan was hashed; one quoted number changed: the pilot
   permutation p-value of rule A1 is 0.11 (500 permutations), not 0.19. Nothing was chosen on it.
6. **The plan says 32 user covariates; the final sample has 33.** One more activity-level dummy passes the
   30-user threshold in the larger sample. The code is unchanged.
7. **Rule A1 (randomization check) failed on the final users, and a diagnostic was added afterwards**
   (`steps/a1b_unseen_pool.py`, addendum A-1b). Two of eleven joint tests reject after Bonferroni correction and the
   permutation test rejects. The departures are tiny (partial R² below 0.0001) and the added diagnostic attributes
   them to draws skipping seen videos. The rule's verdict is reported as failed; the diagnostic is reported next to it.
8. **Scope added by the coordinator during the work** (all in the addendum unless noted):
   - low-value insertion estimates in Study B (already in the original plan, written before it was hashed);
   - Study A scale analysis (`a5`, already in the original plan);
   - coverage audit and Study B on the complete logs of users 0-999 (`b2`, addendum B-1);
   - user-mix standardization (`a6`, addendum A-6); substitution outcome in b1 (addendum B-3).
9. **b1 was changed and rerun on the final users after its first final run** (addendum B-2, B-3). Removed: the ratio
   (IV) estimate and the surrogate-implied product, which had been computed in the first final run and are not
   reported anywhere; the first run's JSON files were overwritten. Added: the content-group tracking check, the
   substitution outcome, and saving the treatment tables for b2. Every other number in `b1_return*.json` is unchanged
   between the two runs (same seeds; checked, see `logs/final_b1_rerun_check.txt`). The plan's "surrogate
   question" is therefore answered by comparing reduced-form effects, not by the planned product.
10. **Wording.** Study B outcomes are called "activity on pool videos" (the Pure release logs nothing else); the plan's
    phrases "next-day activity" and "any logged exposure" mean this. Study A's quantity is "exposure-level
    engagement value under random exposure".
11. **`watch_s_next` in Study B.** The plan's placebo rule looks at "any exposure on day t−1" and passes. The
    watch-seconds outcome shows the same negative coefficient on day t−1 as on day t+1, so its next-day estimate is
    reported as a pre-existing difference, not an effect. This reading was not written into the rule in advance.
12. **Placebos outside the plan's rule that fail.** Watch seconds on day t−1 (Pure logs, main specification,
    t = −2.2) and true activity on day t−1 in the complete logs of 800 users (t = −2.4), both for draw value. They are
    reported in the README next to the placebo named in the rule, which passes.
13. **Complete-log audit sample.** KuaiRand-1K turned out to be users 0-999 of the same release with the same ids,
    so b2 uses the 800 final users among them with the treatments built by b1; the 200 pilot users among them were
    used only to test the code.

## Change made for publication (after all results)

`src/cvlib.py`: the default data location, which was a path on the author's machine, is now `../data_raw/KuaiRand-Pure/data`
(still overridden by `KUAIRAND_DIR`). Paths on the author's machine were replaced by relative ones in `logs/`. No other
line changed and nothing was rerun.

## Corrections recorded at publication, 2026-12-11

Recorded at publication, 2026-12-11, after an external review of the README text. The plan, the addendum, their
hashes, the code and every result file are unchanged; nothing was rerun. The entries below correct or qualify
statements made in the plan, the addendum, earlier entries of this file and the READMEs.

14. **Advertisements.** The plan's paragraph on low-value insertions and the addendum's wording section describe the
    random insertions as not being advertisements. That statement is withdrawn. `a2_value.json`
    (`configs["watch_s|feed_all"].groups.video_type`, level `AD`) lists 76 pool videos typed as AD in the release,
    with 9,294 of the final users' main-feed random exposures. Study B does not exclude videos by type, and its
    output files do not tabulate how many draws are of AD-typed videos. A video type alone does not show that an
    exposure was a paid advertisement. The READMEs now say that the random pool includes these videos and that the
    analysis does not identify an effect of ad insertion. "Low value" denotes the bottom fifth of the watch-time
    score.
15. **Scope of the unseen-pool diagnostic (entry 7).** Entry 7 says the diagnostic attributes the departures to draws
    skipping seen videos. The diagnostic subtracts each trait's mean over the user's unseen videos among the videos
    that appear in the random log (7,529), and the repeat rate is not zero (0.07% of draws). Its result is consistent
    with fewer repeat exposures; it does not establish equal selection probabilities among unseen videos. One of the
    two tests that reject in rule A1 is the drawn video's score on other user folds, which is the treatment of Study
    B. The adjusted tests do not reject only after Bonferroni correction (the unadjusted p for tag 9 is 0.024).
16. **Next-day watch seconds (entries 11 and 12).** Entry 11 reports the next-day watch-seconds estimate as a
    pre-existing difference, not an effect. That reading is withdrawn: the estimate's interval excludes zero
    (−0.20, −0.38 to −0.01), and a similar association with watch seconds on the day before complicates its
    interpretation without showing that the next-day difference existed before the draws. The READMEs no longer
    describe the later outcomes as showing no detectable change.
17. **Video-level "random minus feed log" in `a4_decision.json`.** For each share, `a4_decision.py` computes
    `random_minus_feed` by re-ranking with empirical-Bayes values from the choosing users' feed log restricted to
    users who have main-feed random exposures, inside a delete-one-group jackknife. The `random` and `naive` rows use
    the rankings saved by `a3_adjust.py`, whose feed log is not restricted in this way. At the tag level the two
    agree; at the video level `random_minus_feed.gain_s` (0.4099, 0.5972, 0.8246 at 5%, 10%, 20%) differs from the
    difference of the two rows (0.4102, 0.5975, 0.8263). The README no longer reports the video-level difference.
18. **Timing of the analyses.** The original plan was hashed before the first final-sample run of these sections; the
    final users' logs had already been used in sections 1 to 5 of the repository. The addendum was written after the
    first final results had been seen and hashed before the analyses it adds. After the first final run, a1b was
    added, the planned surrogate calculation was replaced by a descriptive comparison across content groups, and b1
    was rerun with its first-run files overwritten (entry 9); the two withdrawn quantities cannot be recovered from
    the saved files. The code checks the hash of the original plan only; the addendum's hash and both timestamps are
    records in `logs/plan_hash.txt`, not checks made by the code.
19. **Wording and rounding in the READMEs.** The permutation tests of Study B are called permutation diagnostics: they
    permute videos across draws within date and fold and do not keep each user's own candidate set; a test that does
    not reject is not evidence of equivalence. The next-day treatment is a one-unit increase in the day's sum of
    centered scores, each in draw-level standard deviations, or in the centered count of bottom-fifth draws within
    the day's draw-count category; the day's number of draws can depend on earlier draws. Five rounded values in the
    README were corrected to the result files: 0.96 (`a3_adjust.json`, tag rank correlation of the random-exposure
    ranking), 0.0037 (`b1_return.json`, smallest detectable effect of a bottom-fifth draw on the next exposure within
    30 minutes), 0.0036 (upper end of the interval for next-day log exposures per bottom-fifth draw), 0.0066
    (`b2_full_log_audit.json`, smallest detectable effect of a bottom-fifth draw on next-day activity in the full log)
    and −0.007 (lower end of the interval for the next exposure within 5 minutes in the full log). The first date in
    the standard-feed log is 9 April 2022 (`out/release/descriptives.json`); the README gives the logs' dates as 9
    April to 8 May.
