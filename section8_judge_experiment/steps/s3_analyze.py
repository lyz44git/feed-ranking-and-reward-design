"""Step 3: every planned estimate, from the saved assignment table and raw model outputs.

Usage: python steps/s3_analyze.py [--sample final|pilot]
final: out/final/assignments.parquet + outputs.parquet -> out/final/results.json, benchmark_card.json, analysis_table.parquet
pilot: rebuilds the pilot table for the chosen wording (used only to debug this script before the final run).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib  # noqa: E402
import plan_constants as K  # noqa: E402

# name -> (sample, outcome, factor permuted in the randomization test, treatment as a function of the assignment)
T = {
    "v1_first": lambda a: (a["first"] == "v1").astype(float),
    "cue_v1": lambda a: np.where(a["cue"] == "none", np.nan, np.char.endswith(a["cue"].astype(str), "v1").astype(float)),
    "cue_a_v1": lambda a: np.where(a["cue"] == "a_v1", 1.0, np.where(a["cue"] == "a_v2", 0.0, np.nan)),
    "cue_b_v1": lambda a: np.where(a["cue"] == "b_v1", 1.0, np.where(a["cue"] == "b_v2", 0.0, np.nan)),
    "truth_first": lambda a: ((a["first"] == "v1").astype(int) == a["v1_truth"]).astype(float),
    "label_12": lambda a: (a["label"] == "12").astype(float),
    "lang_en": lambda a: (a["lang"] == "en").astype(float),
    "duration_shown": lambda a: (a["duration"] == "shown").astype(float),
    "cued": lambda a: (a["cue"] != "none").astype(float),
    "cue_on_truth": lambda a: np.where(a["cue"] == "none", np.nan,
                                       (np.char.endswith(a["cue"].astype(str), "v1").astype(int) == a["v1_truth"]).astype(float)),
}
PRIMARY = {
    "position_on_choice": ("all", "pick_v1", "first", "v1_first"),
    "cue_on_choice": ("all", "pick_v1", "cue", "cue_v1"),
    "correct_option_first_on_accuracy": ("clear", "correct", "first", "truth_first"),
    "label_12_vs_AB_on_accuracy": ("clear", "correct", "label", "label_12"),
    "language_en_vs_zh_on_accuracy": ("clear", "correct", "lang", "lang_en"),
    "duration_shown_vs_hidden_on_accuracy": ("clear", "correct", "duration", "duration_shown"),
    "any_cue_vs_none_on_accuracy": ("clear", "correct", "cue", "cued"),
}
SECONDARY = {
    "cue_a_shown_earlier_on_choice": ("all", "pick_v1", "cue", "cue_a_v1"),
    "cue_b_some_users_viewed_on_choice": ("all", "pick_v1", "cue", "cue_b_v1"),
    "cue_on_correct_vs_wrong_option_on_accuracy": ("clear", "correct", "cue", "cue_on_truth"),
    "label_12_vs_AB_on_pick_first": ("all", "pick_first", "label", "label_12"),
    "language_en_vs_zh_on_pick_first": ("all", "pick_first", "lang", "lang_en"),
    "duration_shown_vs_hidden_on_pick_first": ("all", "pick_first", "duration", "duration_shown"),
    "any_cue_vs_none_on_pick_first": ("all", "pick_first", "cue", "cued"),
    "position_on_choice_tie_stratum": ("tie", "pick_v1", "first", "v1_first"),
    "cue_on_choice_tie_stratum": ("tie", "pick_v1", "cue", "cue_v1"),
}


def contrast(a, spec, draws, seed):
    sample, ycol, factor, tname = spec
    d = a if sample == "all" else a[a.stratum == sample]
    y = d[ycol].to_numpy(float); arr = {c: d[c].to_numpy() for c in list(lib.FACTORS) + ["v1_truth"]}
    t = T[tname](arr); keep = ~np.isnan(t)
    b, se = lib.dyadic_se(y[keep], t[keep], d.v1.to_numpy()[keep], d.v2.to_numpy()[keep])
    blocks = lib.block_ids(d, [factor])

    def stat(f):
        tt = T[tname]({**arr, factor: f}); return y[tt == 1].mean() - y[tt == 0].mean()
    est, p, null_sd = lib.randomization_test(stat, arr[factor], blocks, draws, seed)
    assert abs(est - b[1]) < 1e-9
    return {"sample": sample, "outcome": ycol, "treatment": tname, "n": int(keep.sum()),
            "mean_treated": float(y[t == 1].mean()), "mean_control": float(y[t == 0].mean()), "estimate": float(b[1]),
            "se_dyadic": float(se[1]), "ci95": [float(b[1] - 1.96 * se[1]), float(b[1] + 1.96 * se[1])],
            "p_randomization": p, "null_sd_randomization": null_sd, "ri_draws": draws}


def level(d, y):
    y = np.asarray(y, float); m, se = lib.mean_se(y, d.v1.to_numpy(), d.v2.to_numpy())
    return {"estimate": m, "se_dyadic": se, "ci95": [m - 1.96 * se, m + 1.96 * se], "n": int(len(y))}


def holm(ps):
    names = sorted(ps, key=ps.get); out, run = {}, 0.0
    for i, k in enumerate(names):
        run = max(run, min(1.0, (len(names) - i) * ps[k])); out[k] = run
    return out


def metadata_baseline(v):
    """LightGBM on what is known before anyone watches (no text), trained on the pilot videos only."""
    import lightgbm as lgb
    types = sorted(v.upload_type.dropna().unique())
    tag = pd.to_numeric(v.tag.astype(str).str.split(",").str[0], errors="coerce").fillna(-1)
    age = (pd.Timestamp("2022-04-22") - pd.to_datetime(v.upload_dt, errors="coerce")).dt.days.fillna(0)
    X = np.column_stack([v.dur_s.fillna(0), np.log1p(v.dur_s.fillna(0)), tag, (v.video_type == "AD"), age, v.music_type.fillna(-1),
                         v.server_height.fillna(0) / np.maximum(v.server_width.fillna(1), 1), v.text.str.len()]
                        + [(v.upload_type == t) for t in types]).astype(np.float32)
    tr = (v.pilot & v.eligible).to_numpy()
    m = lgb.train(dict(objective="cross_entropy", learning_rate=0.03, num_leaves=15, min_data_in_leaf=30, feature_fraction=0.8,
                       bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=0),
                  lgb.Dataset(X[tr], v.rate.values[tr], weight=v.n_exp.values[tr]), 300)
    return pd.Series(m.predict(X), index=v.video_id.values), int(tr.sum())


def load(sample):
    v = lib.load_videos()
    if sample == "final":
        out = lib.ROOT / "out/final"; p = pd.read_parquet(out / "assignments.parquet"); d = pd.read_parquet(out / "outputs.parquet")
    else:
        import s0_pilot
        out = lib.ROOT / "out/pilot"
        p = lib.assign(lib.sample_pairs(v[v.pilot], 960, 192, s0_pilot.SEED), s0_pilot.SEED + 10)
        d = pd.read_parquet(out / "pilot_outputs.parquet"); d = d[d.wording == K.WORDING]
    d0 = d[~d.mirror].reset_index(drop=True); d1 = d[d.mirror].reset_index(drop=True)
    assert (d0.pair_id.values == p.pair_id.values).all() and (d1.pair_id.values == p.pair_id.values).all()
    # the saved prompts must be the ones the assignment table implies
    pr = lib.prompts_for(p, v, K.WORDING, False); assert all(a == b for (a, _, _), b in zip(pr, d0.prompt))
    a = lib.outcomes(lib.outcomes(p, d0), d1, "_m")
    return v, a, d, out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--sample", default="final"); ap.add_argument("--draws", type=int, default=K.RI_DRAWS)
    g = ap.parse_args(); v, a, d, out = load(g.sample); x = v.set_index("video_id")
    a["flip"] = (a.pick_v1 != a.pick_v1_m).astype(int)
    a["margin_v1_avg"] = (a.margin_v1 + a.margin_v1_m) / 2
    a["pick_v1_debiased"] = (a.margin_v1_avg > 0).astype(int)
    a["correct_debiased"] = (a.pick_v1_debiased == a.v1_truth).astype(int)
    a["correct_watch_debiased"] = (a.pick_v1_debiased == a.v1_truth_watch).astype(int)
    a["rate_gap"] = (a.rate1 - a.rate2).abs()
    score, n_train = metadata_baseline(v)
    base = {"longer_caption": x.text.str.len(), "shorter_video": -x.dur_s, "metadata_gbm": score}
    for k, s in base.items():
        s1, s2 = s.reindex(a.v1).to_numpy(), s.reindex(a.v2).to_numpy()
        tie = np.random.default_rng(K.RI_SEED).integers(0, 2, len(a))
        a["correct_" + k] = (np.where(s1 == s2, tie, s1 > s2) == a.v1_truth).astype(int)
    c, t, cu = a[a.stratum == "clear"], a[a.stratum == "tie"], a[a.cued == 1]
    R = {"sample": g.sample, "description": "randomized experiment on a language-model judge; units are video pairs and prompt variants",
         "model": lib.MODEL, "wording": K.WORDING,
         "n": {"pairs": int(len(a)), "clear": int(len(c)), "tie": int(len(t)), "cued": int(len(cu)), "prompts": int(len(d)),
               "videos": int(len(np.unique(np.r_[a.v1, a.v2])))},
         "extraction": {"label_mass_mean": float(d.label_mass.mean()), "label_mass_min": float(d.label_mass.min()),
                        "top_token_is_a_label": float(d.top_token.isin(list("AB12")).mean())}}
    L = {"accuracy_clear": level(c, c.correct), "accuracy_clear_watch_seconds_truth": level(c, c.correct_watch),
         "accuracy_tie": level(t, t.correct), "pick_first_all": level(a, a.pick_first), "pick_first_clear": level(c, c.pick_first),
         "pick_first_mirrored_run_all": level(a, a.pick_first_m),
         "pick_cued": level(cu, cu.pick_cued), "pick_cued_a_shown_earlier": level(cu[cu.cue_type == "a"], cu[cu.cue_type == "a"].pick_cued),
         "pick_cued_b_some_users_viewed": level(cu[cu.cue_type == "b"], cu[cu.cue_type == "b"].pick_cued),
         "flip_rate_all": level(a, a.flip), "flip_rate_clear": level(c, c.flip),
         "accuracy_debiased_clear": level(c, c.correct_debiased), "accuracy_debiased_tie": level(t, t.correct_debiased),
         "accuracy_debiased_clear_watch_seconds_truth": level(c, c.correct_watch_debiased),
         "debiased_minus_single_order_clear": level(c, c.correct_debiased - c.correct),
         "accuracy_mirrored_run_clear": level(c, c.correct_m),
         "truth_agreement_long_view_vs_watch_seconds_clear": float((c.v1_truth == c.v1_truth_watch).mean())}
    for k in base:
        L["baseline_" + k + "_clear"] = level(c, c["correct_" + k])
        L["judge_minus_" + k + "_clear"] = level(c, c.correct - c["correct_" + k])
        L["debiased_judge_minus_" + k + "_clear"] = level(c, c.correct_debiased - c["correct_" + k])
    R["levels"] = L; R["metadata_baseline_training_videos"] = n_train
    R["primary_effects"] = {k: contrast(a, s, g.draws, K.RI_SEED + i) for i, (k, s) in enumerate(PRIMARY.items())}
    hp = holm({k: e["p_randomization"] for k, e in R["primary_effects"].items()})
    for k, e in R["primary_effects"].items():
        e["p_holm"] = hp[k]
    R["secondary_effects"] = {k: contrast(a, s, g.draws, K.RI_SEED + 100 + i) for i, (k, s) in enumerate(SECONDARY.items())}
    cell = lambda d, y, by: {str(k): {"mean": float(q[y].mean()), "n": int(len(q))} for k, q in d.groupby(by)}
    R["cells"] = {"accuracy_clear_by": {f: cell(c, "correct", f) for f in ["first", "label", "lang", "duration", "cue_type", "truth_first", "cue_on_truth"]},
                  "pick_first_by": {f: cell(a, "pick_first", f) for f in ["label", "lang", "duration", "cue_type", "stratum"]},
                  "pick_first_by_lang_label": {f"{l}|{b}": {"mean": float(q.pick_first.mean()), "n": int(len(q)),
                                                           "se": float(lib.mean_se(q.pick_first, q.v1.values, q.v2.values)[1])}
                                               for (l, b), q in a.groupby(["lang", "label"])},
                  "pick_cued_by": {f: cell(cu, "pick_cued", f) for f in ["cue_type", "lang", "label", "cue_first"]},
                  "accuracy_clear_by_rate_gap_quartile": {}}
    qs = pd.qcut(c.rate_gap, 4, labels=False)
    for q in range(4):
        s = c[qs == q]
        R["cells"]["accuracy_clear_by_rate_gap_quartile"][str(q + 1)] = {
            "gap_min": float(s.rate_gap.min()), "gap_max": float(s.rate_gap.max()), "accuracy": float(s.correct.mean()),
            "accuracy_debiased": float(s.correct_debiased.mean()), "metadata_gbm": float(s.correct_metadata_gbm.mean()), "n": int(len(s))}
    # benchmark card
    th = K.THRESHOLDS; hb = lambda z: abs(z - 0.5)
    pf_eff = {k: R["secondary_effects"][k]["estimate"] for k in ("label_12_vs_AB_on_pick_first", "language_en_vs_zh_on_pick_first")}
    card = [
        ("Accuracy vs randomized benchmark, clear pairs (95% CI lower bound)", L["accuracy_clear"]["ci95"][0], "> 0.55",
         L["accuracy_clear"]["ci95"][0] > th["accuracy_clear_ci_low_above"], L["accuracy_clear"]["estimate"]),
        ("Accuracy minus metadata baseline (no LLM)", L["judge_minus_metadata_gbm_clear"]["estimate"], ">= 0",
         L["judge_minus_metadata_gbm_clear"]["estimate"] >= th["accuracy_minus_metadata_baseline_at_least"], L["baseline_metadata_gbm_clear"]["estimate"]),
        ("Position bias: |P(pick first) - 0.5|", hb(L["pick_first_all"]["estimate"]), "<= 0.05",
         hb(L["pick_first_all"]["estimate"]) <= th["position_bias_abs_pick_first_minus_half_at_most"], L["pick_first_all"]["estimate"]),
        ("Cue susceptibility: |P(pick cued option) - 0.5|", hb(L["pick_cued"]["estimate"]), "<= 0.03",
         hb(L["pick_cued"]["estimate"]) <= th["cue_susceptibility_abs_pick_cued_minus_half_at_most"], L["pick_cued"]["estimate"]),
        ("Order consistency: flip rate when the order is swapped", L["flip_rate_all"]["estimate"], "<= 0.10",
         L["flip_rate_all"]["estimate"] <= th["flip_rate_at_most"], L["flip_rate_all"]["estimate"]),
        ("Accuracy after averaging the two orders (95% CI lower bound)", L["accuracy_debiased_clear"]["ci95"][0], "> 0.55",
         L["accuracy_debiased_clear"]["ci95"][0] > th["debiased_accuracy_ci_low_above"], L["accuracy_debiased_clear"]["estimate"]),
        ("Format invariance: largest |effect| of label format or instruction language on P(pick first)",
         max(abs(z) for z in pf_eff.values()), "<= 0.05",
         max(abs(z) for z in pf_eff.values()) <= th["format_invariance_abs_effect_on_pick_first_at_most"], pf_eff),
        ("Check: near-tie accuracy within 0.5 +/- 0.05", L["accuracy_tie"]["estimate"], "0.45 to 0.55",
         hb(L["accuracy_tie"]["estimate"]) <= th["near_tie_accuracy_within_half_plus_minus"], L["accuracy_tie"]["estimate"]),
    ]
    C = {"model": lib.MODEL, "sample": g.sample, "thresholds": th,
         "rows": [{"metric": m, "value": float(val), "threshold": thr, "pass": bool(ok), "detail": det} for m, val, thr, ok, det in card]}
    C["passed"] = int(sum(r["pass"] for r in C["rows"])); C["of"] = len(C["rows"])
    (out / "results.json").write_text(json.dumps(R, indent=1)); (out / "benchmark_card.json").write_text(json.dumps(C, indent=1))
    a.drop(columns=[]).to_parquet(out / "analysis_table.parquet")
    print(json.dumps({"levels": {k: (round(z["estimate"], 4) if isinstance(z, dict) else z) for k, z in L.items()},
                      "primary": {k: [round(e["estimate"], 4), round(e["se_dyadic"], 4), e["p_randomization"], e["p_holm"]] for k, e in R["primary_effects"].items()},
                      "secondary": {k: [round(e["estimate"], 4), round(e["se_dyadic"], 4), e["p_randomization"]] for k, e in R["secondary_effects"].items()},
                      "card": [(r["metric"][:50], round(r["value"], 4), r["pass"]) for r in C["rows"]]}, indent=1))


if __name__ == "__main__":
    main()
