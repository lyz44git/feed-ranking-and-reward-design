# Deviations from the analysis plan

Plan hash and time: `logs/plan_hash.txt` (2026-12-11T18:29:41Z). The final run started three seconds later and
finished at 12:54 local time (18:54Z); it ran once, without interruption.

None of the planned estimates, samples, prompts, seeds or thresholds changed. Notes on things the plan did not
cover:

1. `steps/s4_figures.py` was written while the final run was in progress and its layout was adjusted after the
   results existed. It only draws numbers already in `out/final/results.json` and `benchmark_card.json`.
2. `steps/lib.py`, `plan_constants.py`, `s1_assign.py`, `s2_run_judge.py` and `s3_analyze.py` are unchanged since
   the hashes recorded in `logs/plan_hash.txt`.
3. The plan's row 8 ("check") is counted in the card's "1 of 8 rows pass". It checks the benchmark, not the judge;
   on the seven rows about the judge, none pass.
4. Read after the fact, not planned: cue b ("some users have already viewed this video") is not strictly free of
   meaning; a reader could take it as weak evidence of popularity. Cue a ("shown earlier today") is the cleaner
   test of an uninformative sentence, and it is reported separately as planned.

## Change made for publication (after all results)

`steps/lib.py`: the data location, which was a path on the author's machine, is now read from the environment
variable `KUAIRAND_RAW` (default `../data_raw`). No other line changed and nothing was rerun. The file's SHA-256
recorded with the plan is `957f70aa66668c03d4bd4356b5d524f4f3ebb32eb1a2b921e3edd822e5e2e5b4`; the published file's is `ce2aea5b6f046493763061c15621722b6fa07eff6423f4927ef13dd9f8eb895f`.

## Corrections recorded at publication, 2026-12-11

Recorded at publication, 2026-12-11, after an external review of the README text. The plan, its hash, the scripts of
the run and every result file are unchanged; nothing was rerun.

5. **Coding of tied label scores.** In 30 of the 13,440 prompts (17 in the original order, 13 in the reversed order;
   30 different pairs) the log-probabilities of the two labels are exactly equal. `lib.outcomes` codes the two kinds
   of outcome separately. The first-position statistic (`pick_first`, from `margin_pos1 > 0`) counts strict wins, so
   a tie counts as not choosing the first option. Video-level choices (`pick_v1`, from `margin_v1 > 0`) assign tied
   scores to v2, the second video of the pair. These conventions break the identity stated in the plan for the
   position effect, "equals 2 P(pick first) - 1": in 6 tied original-order prompts v2 was listed first, and
   2 × 0.382143 − 1 = −0.235714 differs from the estimated position effect, −0.233929. The flip rate, the cue
   outcomes, accuracy and the averaged pick use the video-level coding (in 9 pairs the log-odds averaged over the two
   orders are exactly zero and the averaged pick is v2). The results are left as computed; the READMEs describe the
   38.2% statistic as the share of pairs in which the judge scored the first option strictly higher.
6. **Scripts at the time of the run.** The scripts matched the recorded hashes at the time of the run; for
   publication only the data path in `lib.py` changed (see the section above).
7. **Intervals by quartile of the rate gap.** The plan lists accuracy by quartile of the rate gap among the levels
   reported with 95% intervals. `results.json` has the point estimates only; the README reports them without
   intervals.
8. **Thresholds and interpretation.** The author chose the card's thresholds after the pilot and fixed them before the
   final run. The card's "1 of 8 rows pass" (entry 3) is reported as: the judge met none of the seven performance
   criteria, and the near-tie check passed. The plan's reasoning describes the metadata baseline as a model that
   costs nothing to run; it was trained on labeled pilot videos, and the READMEs call it a trained metadata model.
   The cue contrast compares a note on the focal video with the note on the other video, not with no note, and cue b
   conveys popularity. That averaging log-odds over the two orders did not measurably improve accuracy cannot
   separate limitations of the inputs, the prompt and the model; earlier README text that attributed the shortfall to
   missing signal, or treated the result as an upper bound, was withdrawn.
