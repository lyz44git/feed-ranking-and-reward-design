"""Power for the planned sample, from the pilot's variances. Usage: python steps/s0b_power.py

Minimum detectable effect at 80% power, two-sided 5%, for every planned contrast: outcome SD 0.5 (binary outcomes
near one half, as in the pilot), standard errors inflated by the design factor for videos shared across pairs.
A simulation checks the randomization test's power at the computed MDE. Writes out/pilot/power.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib  # noqa: E402
import plan_constants as K  # noqa: E402


def main():
    pil = json.loads((lib.ROOT / "out/pilot/pilot.json").read_text())["wording"][K.WORDING]
    nc, nt = K.N_CLEAR, K.N_TIE; n = nc + nt; sd, f = 0.5, K.DESIGN_FACTOR
    two = lambda n1, n0: f * sd * np.sqrt(1 / n1 + 1 / n0)
    rows = {
        "position_on_choice_all_pairs": two(n / 2, n / 2),
        "cue_target_on_choice_cued_pairs": two(n / 3, n / 3),
        "cue_target_on_choice_one_cue_type": two(n / 6, n / 6),
        "correct_option_first_on_accuracy_clear": two(nc / 2, nc / 2),
        "label_on_accuracy_clear": two(nc / 2, nc / 2),
        "language_on_accuracy_clear": two(nc / 2, nc / 2),
        "duration_on_accuracy_clear": two(nc / 2, nc / 2),
        "any_cue_on_accuracy_clear": two(2 * nc / 3, nc / 3),
        "cue_on_correct_vs_wrong_on_accuracy_clear": two(nc / 3, nc / 3),
        "factor_on_pick_first_all_pairs": two(n / 2, n / 2),
        "accuracy_level_clear_vs_one_half": f * sd / np.sqrt(nc),
        "accuracy_level_tie_vs_one_half": f * sd / np.sqrt(nt),
    }
    res = {"n_clear": nc, "n_tie": nt, "prompts_incl_mirror": 2 * n, "design_factor": f, "outcome_sd": sd,
           "pilot_se_ratios": {k: v["ratio"] for k, v in pil["effects"].items()},
           "minutes_expected": 2 * n / json.loads((lib.ROOT / "out/pilot/pilot.json").read_text())["prompts_per_second"] / 60,
           "contrasts": {k: {"se": float(s), "mde_80": lib.mde(s)} for k, s in rows.items()}}
    # simulation: randomization test of a 50/50 factor on accuracy in the clear stratum, true effect = MDE (iid outcomes)
    p = pd.DataFrame({"pair_id": np.arange(nc), "stratum": "clear", "v1": 0, "v2": 1, "v1_truth": 1, "v1_truth_watch": 1})
    eff = lib.mde(0.5 * np.sqrt(4 / nc)); rej = []
    for s in range(300):
        a = lib.assign(p, s); t = (a.label == "12").to_numpy().astype(int); blocks = lib.block_ids(a, ["label"])
        y = (np.random.default_rng(10_000 + s).random(nc) < 0.5 - eff / 2 + eff * t).astype(float)
        rej.append(lib.randomization_test(lambda z: lib.diff_means(y, z), t, blocks, draws=199, seed=s)[1] <= 0.05)
    res["simulation"] = {"true_effect": eff, "sims": 300, "ri_draws": 199, "rejection_rate": float(np.mean(rej)),
                         "note": "iid outcomes, so the effect is the MDE without the design factor"}
    (lib.ROOT / "out/pilot/power.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
