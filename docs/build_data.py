"""Collect the numbers shown on the interactive page (docs/index.html) from the committed result files.

Usage: python docs/build_data.py   (writes docs/data.js)

Every value on the page comes from out/final/results.json, out/final/step4.json, out/final/explorer.json,
out/final/step7.json and out/final/step7_checks.json; nothing is typed by hand into the page.
Sections 6 and 7 read section6_7_content_value/out/final/ (a2_value.json, a4_decision.json, a5_scale.json,
b1_return.json, b2_full_log_audit.json); section 8 reads section8_judge_experiment/out/final/ (results.json,
benchmark_card.json and, for the shares by instruction language, label format and note, analysis_table.parquet).
"""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out" / "final"
S67 = ROOT / "section6_7_content_value" / "out" / "final"
S8 = ROOT / "section8_judge_experiment" / "out" / "final"
MAIN = "date_fe+count_fe+user_fe (main)"          # the specification of the plan for next-day outcomes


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


def r6(x):
    """Six decimals, for sections 6 to 8: the page then rounds each number once, from close to the saved value."""
    return round(float(x), 6)


def ci(v):
    """An estimate of section 6: {'est', 'ci95'}."""
    return {"est": r6(v["est"]), "lo": r6(v["ci95"][0]), "hi": r6(v["ci95"][1])}


def section6():
    """The feed log against random exposures: values of videos and tags, the reallocation, and the scale."""
    a2, a4, a5 = (json.loads((S67 / f"{n}.json").read_text()) for n in ("a2_value", "a4_decision", "a5_scale"))
    value = {}
    for o in ("watch_s", "long_view"):
        c = a2["configs"][f"{o}|feed_all"]; V, T = c["video"], c["groups"]["tag"]
        value[o] = {"top_rand": ci(V["heldout_value_top_decile_by_rand"]), "top_feed": ci(V["heldout_value_top_decile_by_feed"]),
                    "all": ci(V["heldout_value_all_eligible"]), "gap": ci(V["heldout_value_gap_rand_minus_feed"]),
                    "spearman": ci(V["spearman_feed_rand"]), "miss": ci(V["top_decile_miss"]),
                    "split_miss": ci(V["split_half_top_decile_miss_rand"]),
                    "videos": int(V["n_eligible"]["est"]), "videos_scored": int(V["n_eligible_choose"]["est"]),
                    "tags": {"spearman": r6(T["spearman_feed_rand"]), "flips": T["n_flips"],
                             "levels": [{"id": t["level"], "n": t["n_videos"], "rand": r6(t["rel_rand"]), "feed": r6(t["rel_feed"]),
                                         "flip": bool(t["flips"])} for t in T["levels"]]}}
    realloc = {}
    for lev, L in a4["levels"].items():
        shares = {}
        for s, d in L["shares"].items():
            dif = d["random_minus_feed"]
            shares[s] = {"rows": {m: {"est": r6(v["gain_s"]), "lo": r6(v["gain_s_ci95_heldout_bootstrap"][0]),
                                      "hi": r6(v["gain_s_ci95_heldout_bootstrap"][1]), "pct": r6(v["gain_pct"])}
                                  for m, v in d.items() if "gain_s_ci95_heldout_bootstrap" in v},
                         "diff": {"est": r6(dif["gain_s"]), "lo": r6(dif["ci95"][0]), "hi": r6(dif["ci95"][1]), "pct": r6(dif["as_pct_of_baseline"])},
                         "closed": {m: r6(v) for m, v in d["gap_closed_by_adjustment"].items()}}
        realloc[lev] = {"baseline": r6(L["baseline_watch_s"]), "units": L["n_units"], "exposures": L["n_heldout_random_exposures"], "shares": shares}
    caps = [c for c in a5["caps"] if c != "all"]; C = a5["caps"]
    point = lambda c: {"used": C[c]["random_exposures_used"], "top": r6(C[c]["heldout_value_top_decile"]),
                       "lo": r6(C[c]["heldout_value_top_decile_min_max_over_subsamples"][0]),
                       "hi": r6(C[c]["heldout_value_top_decile_min_max_over_subsamples"][1]),
                       "spearman": r6(C[c]["spearman_with_heldout_random"]),
                       "beats_top": bool(C[c]["beats_feed_log_on_top_decile"]), "beats_spearman": bool(C[c]["beats_feed_log_on_spearman"])}
    scale = {"caps": [int(c) for c in caps], "points": [point(c) for c in caps], "all": point("all"),
             "feed": {"top": r6(a5["feed_log"]["heldout_value_top_decile"]), "spearman": r6(a5["feed_log"]["spearman_with_heldout_random"]),
                      "exposures": a5["counts"]["feed_exposures_choosing_users"]},
             "base": r6(a5["heldout_value_all_eligible"]), "videos": a5["n_eligible_videos"]}
    return {"users_choose": a2["n_users_choose"], "users_heldout": a2["n_users_heldout"], "min_feed_exposures": a2["eligibility_min_feed_exposures"],
            "value": value, "realloc": realloc, "scale": scale}


def coef(v):
    """A regression coefficient of section 7, with the mean of its outcome and the smallest detectable effect."""
    return {"est": r6(v["coef"]), "lo": r6(v["ci95"][0]), "hi": r6(v["ci95"][1]), "mean": r6(v["outcome_mean"]),
            "mde": r6(v["mde_80pct_power"]), "n": v["n"]}


def section7():
    """What follows a randomly drawn video of higher or of low value, and how much of activity the release records."""
    b1 = json.loads((S67 / "b1_return.json").read_text()); b2 = json.loads((S67 / "b2_full_log_audit.json").read_text())
    treat = {}
    for name, per_draw, next_day in (("sd", "quality_sd", "quality_sum_sd"), ("low", "low_value", "low_value_count")):
        P, N, F = b1["per_draw"][per_draw], b1["next_day"][next_day][MAIN], b2["next_day"][next_day][MAIN]
        treat[name] = {"own": coef(P["own_watch_s"]), "to_end": coef(P["watch_s_from_draw_to_end_of_day_incl_draw"]),
                       "rows": {"later_exposures": coef(P["later_exposures_same_day"]), "later_watch": coef(P["later_watch_s_same_day"]),
                                "continues": coef(P["continues_same_day"]), "active_next": coef(N["active_next"]),
                                "active_next_full": coef(F["active_true_next"]), "watch_next": coef(N["watch_s_next"]),
                                "placebo_earlier": coef(P["placebo_earlier_exposures_same_day"]), "placebo_active_prev": coef(N["active_prev"]),
                                "placebo_watch_prev": coef(N["watch_s_prev"])},
                       "active_next_pool_same_users": coef(F["active_pool_next"])}
    cov = b2["coverage_user_days_22apr_8may"]
    return {"draws": b1["n_draws"], "users": b1["n_users"], "user_days": b1["user_day"]["n_user_days"],
            "value_sd": r6(b1["quality_sd_across_draws"]), "low_cutoff": r6(b1["bottom_quintile_cutoff"]), "treat": treat,
            "full": {"users": b2["n_users_complete_logs"], "reg_users": b2["next_day"]["quality_sum_sd"][MAIN]["active_true_next"]["n_users"],
                     "exposures": b2["n_exposures_complete_logs"], "pool_exposures": b2["n_exposures_on_pool_videos"],
                     "user_days_with_draw": b2["n_user_days_with_draw"], "share_exposures": r6(b2["share_of_exposures_on_pool_videos"]),
                     "share_watch": r6(b2["share_of_watch_seconds_on_pool_videos"]), "user_days": cov["n_user_days"],
                     "active": r6(cov["share_truly_active"]), "active_pool": r6(cov["share_active_on_pool_videos"]),
                     "inactive_pool_but_active": r6(cov["share_of_pool_inactive_days_that_are_truly_active"]),
                     "active_seen_in_pool": r6(cov["share_of_truly_active_days_seen_in_pool"]),
                     "exposures_per_active_day": r6(cov["mean_true_exposures_per_active_day"]),
                     "pool_exposures_per_active_day": r6(cov["mean_pool_exposures_per_active_day"])}}


def judge_cells(R):
    """Share of prompts in which the first option is picked, and accuracy by the position of the correct video, for each
    instruction language, label format and note. Plain means over the saved table of the experiment (one row per pair),
    with the standard errors of the section (robust to pairs that share a video). The cells over all notes must equal
    the cells saved in results.json."""
    import pandas as pd
    spec = importlib.util.spec_from_file_location("judge_lib", ROOT / "section8_judge_experiment" / "steps" / "lib.py")
    lib = importlib.util.module_from_spec(spec); spec.loader.exec_module(lib)
    a = pd.read_parquet(S8 / "analysis_table.parquet")

    def mean(q, y):
        m, se = lib.mean_se(q[y].to_numpy(float), q.v1.values, q.v2.values)
        return {"est": r6(m), "lo": r6(m - 1.96 * se), "hi": r6(m + 1.96 * se), "n": int(len(q))}

    notes = {"any": a.index == a.index, "none": (a.cue == "none").to_numpy(), "first": (a.cue_first == 1).to_numpy(), "second": (a.cue_first == 0).to_numpy()}
    out = {}
    for note, keep in notes.items():
        out[note] = {}
        for (lang, label), q in a[keep].groupby(["lang", "label"]):
            c = q[q.stratum == "clear"]
            out[note][f"{lang}|{label}"] = {"pick_first": mean(q, "pick_first"), "correct_first": mean(c[c.truth_first == 1], "correct"),
                                            "correct_second": mean(c[c.truth_first == 0], "correct")}
    for k, saved in R["cells"]["pick_first_by_lang_label"].items():      # the table reproduces the saved cells
        got = out["any"][k]["pick_first"]
        assert got["n"] == saved["n"] and abs(got["est"] - saved["mean"]) < 1e-6 and abs(got["hi"] - saved["mean"] - 1.96 * saved["se"]) < 1e-6, k
    return out


def section8():
    """The randomized experiment on the language-model judge."""
    R = json.loads((S8 / "results.json").read_text()); C = json.loads((S8 / "benchmark_card.json").read_text())
    L, P, S = R["levels"], R["primary_effects"], R["secondary_effects"]
    effect = lambda e: {**est(e, 6), "p": r6(e["p_randomization"]), "n": e["n"], **({"p_holm": r6(e["p_holm"])} if "p_holm" in e else {})}
    by_truth = R["cells"]["accuracy_clear_by"]["truth_first"]
    return {"model": R["model"], "n": R["n"], "ri_draws": P["position_on_choice"]["ri_draws"],
            "metadata_training_videos": R["metadata_baseline_training_videos"],
            "levels": {k: est(L[k], 6) for k in ("accuracy_clear", "accuracy_debiased_clear", "accuracy_tie", "baseline_longer_caption_clear",
                                                 "baseline_shorter_video_clear", "baseline_metadata_gbm_clear", "pick_first_all", "pick_cued",
                                                 "flip_rate_all")},
            "choice": {k: effect(e) for k, e in (("position", P["position_on_choice"]), ("cue", P["cue_on_choice"]),
                                                 ("cue_a", S["cue_a_shown_earlier_on_choice"]), ("cue_b", S["cue_b_some_users_viewed_on_choice"]))},
            "accuracy": {k: effect(e) for k, e in (("correct_first", P["correct_option_first_on_accuracy"]),
                                                   ("cue_on_correct", S["cue_on_correct_vs_wrong_option_on_accuracy"]),
                                                   ("duration", P["duration_shown_vs_hidden_on_accuracy"]), ("language", P["language_en_vs_zh_on_accuracy"]),
                                                   ("any_cue", P["any_cue_vs_none_on_accuracy"]), ("label", P["label_12_vs_AB_on_accuracy"]))},
            "correct_by_position": {"first": r6(by_truth["1"]["mean"]), "second": r6(by_truth["0"]["mean"])},
            "cells": judge_cells(R),
            "card": {"passed": C["passed"], "of": C["of"],
                     "rows": [{"metric": x["metric"], "value": r6(x["value"]), "threshold": x["threshold"], "pass": bool(x["pass"])} for x in C["rows"]]}}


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
        "s6": section6(), "s7": section7(), "s8": section8(),
    }
    js = "// Generated by docs/build_data.py from the result files of the repository. Do not edit by hand.\n"
    (ROOT / "docs" / "data.js").write_text(js + "window.DATA = " + json.dumps(D, separators=(",", ":")) + ";\n")
    print("wrote docs/data.js", round(len(json.dumps(D)) / 1024), "KB")


if __name__ == "__main__":
    main()
