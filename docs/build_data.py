"""Collect the numbers shown on the interactive page (docs/index.html) from the committed result files.

Usage: python docs/build_data.py   (writes docs/data.js)

Every value on the page comes from out/final/results.json, out/final/step4.json, out/final/explorer.json,
out/final/step7.json and out/final/step7_checks.json; nothing is typed by hand into the page.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out" / "final"


def r(x, k=4):
    return round(float(x), k)


def est(v, k=4):
    return {"est": r(v["estimate"], k), "lo": r(v["ci95"][0], k), "hi": r(v["ci95"][1], k)}


POLICIES = ["transformer", "lgb_history_summaries", "linear_all_outcomes", "linucb", "thompson", "greedy_linear",
            "uniform_then_linear", "epsilon_greedy_trees", "greedy_trees", "uniform_then_trees", "standard_unweighted",
            "standard_ips", "standard_dr", "shown_at_random"]


def standard_feed(C, top, clip):
    """The standard-feed weights of step 7, or of one of the checks run after it (steps/s8_checks.py)."""
    P = C["propensity"]
    pol = {clip: {k: r(v["long_view"]["estimate"]) for k, v in top.items()}}
    pol.update({c: {k: r(v[k]["long_view"]) for k in v} for c, v in C["policies_at_other_clips"].items()})
    return {"trees": P["trees"]["propensity"], "auc": r(P["auc_logged_against_uniform_draws"], 3),
            "clips": {c: {"ess": r(P["clip_sensitivity"][c]["effective_sample_share"]),
                          "clipped": r(P["clip_sensitivity"][c]["share_clipped"]), **pol[c]} for c in sorted(pol, key=int)},
            "check": {k: est(C["showing_at_random"]["long_view"][k])
                      for k in ("random_exposures", "standard_feed_mean", "self_normalized_ips", "doubly_robust")}}


def step7():
    S7 = json.loads((OUT / "step7.json").read_text())
    CK = json.loads((OUT / "step7_checks.json").read_text())
    pv, runs, clip = S7["policy_value_top10pct"], S7["bandits"]["runs"], str(int(S7["settings"]["clip"]))
    V = CK["standard_feed"]; weighted = ("standard_ips", "standard_dr", "standard_dr_loss")
    standard = {"planned": standard_feed(S7["standard_feed"], {**{k: pv[k] for k in weighted[:2]},
                                                              weighted[2]: V["as_planned"]["policy_value_top10pct"][weighted[2]]}, clip)}
    for k in ("no_tree_limit", "no_tree_limit_counts_from_other_folds"):
        standard[k] = standard_feed(V[k]["standard_feed"], {n: V[k]["policy_value_top10pct"][n] for n in weighted}, clip)
    same = CK["same_number_of_outcomes"]["policy_value_top10pct"]
    return {"top": {k: {n: est(pv[k][n]) for n in ("long_view", "watch_seconds")} for k in POLICIES},
            "diff": {k: est(S7["difference_from_transformer"][k]["long_view"]) for k in POLICIES if k != "transformer"},
            "cohorts": S7["settings"]["checkpoints"], "train_outcomes": S7["bandits"]["train_random_exposures"],
            "outcomes_seen": [round(x) for x in runs["linucb"]["learning_curve"]["outcomes_seen"]],
            "curve": {k: [r(x) for x in v["learning_curve"]["top10pct_long_view"]] for k, v in runs.items()},
            "while_learning": {k: r(v["long_view_of_exposures_shown_while_learning"]) for k, v in runs.items()},
            "same_outcomes": {k: est(same[k]["long_view"]) for k in ("transformer_on_exposures_shown_at_random", "transformer_on_exposures_linucb_chose")},
            "standard_exposures": S7["standard_feed"]["standard_train_exposures"], "clip": clip, "standard": standard}


def main():
    R = json.loads((OUT / "results.json").read_text())
    S4 = json.loads((OUT / "step4.json").read_text())
    SE = json.loads((OUT / "sensitivity.json").read_text())
    X = json.loads((OUT / "explorer.json").read_text())
    s1, s2, s3 = R["step1"], R["step2"], R["step3"]
    pv2, pv3, off = s2["policy_value_top10pct"], s3["policy_value_top10pct"], s2["usual_offline_check"]
    names = ["long_view", "watch_seconds", "completion", "duration"]
    D = {
        "test": {"users": R["test"]["users"], "exposures": R["test"]["random_exposures"],
                 "long_view_random": r(R["test"]["long_view_rate_random"]),
                 "long_view_standard_feed": r(R["test"]["long_view_rate_standard_feed"])},
        "step1": {k: {"auc": r(v["auc"]), "within": est(v["within_user_auc"]), "top_long_view": est(v["top10pct_long_view"])}
                  for k, v in s1["models"].items()},
        "step2": {"top": {k: {n: est(pv2[k][n]) for n in ("long_view", "watch_seconds")} for k in pv2},
                  "offline": {k: {"auc_standard": r(v["auc_on_standard_feed"]), "auc_random": r(v["auc_on_random_exposures"]),
                                  "within_random": r(v["within_user_auc_on_random_exposures"]),
                                  "pred_over_actual": r(v["predicted_over_actual_on_random_exposures"], 2)} for k, v in off.items()},
                  "difference_long_view": est(s2["difference_long_view"])},
        "step3": {k: {n: est(v[n]) for n in names} for k, v in pv3.items()},
        "step3_diff_watch": est(s3["watch_time_minus_completion__watch_seconds"], 2),
        "step3_completion_vs_random": est(s3["completion_minus_random__watch_seconds"], 2),
        "shares": X["shares"], "random": X["random"], "curves": X["curves"], "calibration": X["calibration"],
        "length_edges": X["length_edges"], "length_of_picks": X["length_of_picks"],
        "step4": {"videos": S4["videos"]["test"], "exposures": S4["test_exposures"], "users": S4["test_users"],
                  "auc": {k: est(v) for k, v in S4["within_user_auc"].items()},
                  "corr": {k: r(v["weighted_pearson_with_observed_rate"], 3) for k, v in S4["video_level"].items()},
                  "by_decile": X["cold_start"]["by_decile"], "overall_rate": X["cold_start"]["overall_rate"],
                  "scatter": X["cold_start"]["scatter"]},
        "sensitivity": {"zero_share": SE["zero_length"]["share"],
                        "zero_top": {k: v["share"] for k, v in SE["zero_length"]["top10pct"].items()}},
        "step7": step7(),
    }
    js = "// Generated by docs/build_data.py from the result files of the repository. Do not edit by hand.\n"
    (ROOT / "docs" / "data.js").write_text(js + "window.DATA = " + json.dumps(D, separators=(",", ":")) + ";\n")
    print("wrote docs/data.js", round(len(json.dumps(D)) / 1024), "KB")


if __name__ == "__main__":
    main()
