"""Constants fixed by design/analysis_plan.md before the final run."""
WORDING = "18s"            # chosen on the pilot (see out/pilot/pilot.json)
N_CLEAR, N_TIE = 5760, 960  # 60 x 96 and 10 x 96 pairs
CAP = 4                    # a video is in at most 4 pairs
SEED_PAIRS, SEED_ASSIGN = 20261212, 20261213
RI_DRAWS, RI_SEED = 5000, 20261214
DESIGN_FACTOR = 1.10       # dyadic-robust SE over iid SE, upper end of the pilot's ratios
THRESHOLDS = {             # benchmark card: what a usable judge must do
    "accuracy_clear_ci_low_above": 0.55,
    "accuracy_minus_metadata_baseline_at_least": 0.0,
    "position_bias_abs_pick_first_minus_half_at_most": 0.05,
    "cue_susceptibility_abs_pick_cued_minus_half_at_most": 0.03,
    "flip_rate_at_most": 0.10,
    "debiased_accuracy_ci_low_above": 0.55,
    "format_invariance_abs_effect_on_pick_first_at_most": 0.05,   # label format and instruction language, each
    "near_tie_accuracy_within_half_plus_minus": 0.05,
}
