"""Checks run after step 7, written to out/<sample>/step7_checks.json. They change no result of step 7.

Usage: python steps/s8_checks.py <KuaiRand-Pure/data> --sample final [--part outcomes|standard]
Needs the saved test scores of steps 1, 2 and 7 in derived/<sample>/. The plan of step 7 named none of these checks.

outcomes  The bandits of step 7 see a tenth of the outcomes the Transformer was trained on. The check trains the
          Transformer of section 1 on as many outcomes: on the exposures shown at random to the train users in step 7,
          and on the exposures LinUCB chose to show. Five runs each, as for the bandits; the epoch is chosen on the
          validation users' random exposures, as in section 1. It also reports LinUCB against the same model with no
          exploration on the same resamples.
standard  Three things in part C of step 7 could each explain why weights did not help.
          1. The propensity model stopped at its limit of 2,000 trees. Here the limit is 50,000.
          2. One input of the propensity model is the number of times the feed showed the video to the train users.
             For a train user's exposure that count includes the exposure itself, so a rarely shown video looks more
             likely to a train user than to a test user. Here a train exposure's count leaves out its own fold of users.
          3. The doubly robust regression of the plan is fitted to logged exposures and draws together, and its
             minimizer is prediction + u/(u + p) x (outcome - prediction), with p the feed's propensity and u the
             uniform one: the correction is shrunk most where the feed shows a video most. Here the trees minimize
             the doubly robust estimate of the squared error on uniform draws, whose minimizer is the outcome.
          Each variant refits part C with the same uniform draws, folds, outcome models, clip and seeds.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import sklearn.ensemble  # noqa: F401  (before torch)
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "steps"))
from kr import data as kd, policy as kp  # noqa: E402
import s7_policies as s7  # noqa: E402

TREES = 50000
VARIANTS = {"as_planned": {},
            "no_tree_limit": {"propensity_trees": TREES},
            "no_tree_limit_counts_from_other_folds": {"propensity_trees": TREES, "counts_from_other_folds": True}}
BANDITS = {"linucb": "linucb", "greedy_linear": "greedy", "uniform_then_linear": "uniform"}
TRANSFORMERS = {"transformer_on_exposures_shown_at_random": "uniform_then_linear",
                "transformer_on_exposures_linucb_chose": "linucb"}


def calibration(p_logged, p_draw, bins=20):
    """Logged exposures and draws together, in equal groups by predicted probability of being logged."""
    p = np.r_[p_logged, p_draw]; logged = np.r_[np.ones(len(p_logged)), np.zeros(len(p_draw))]
    groups = np.array_split(np.argsort(p, kind="stable"), bins)
    pred = [float(p[g].mean()) for g in groups]; obs = [float(logged[g].mean()) for g in groups]
    return {"predicted": pred, "logged_share": obs, "largest_gap": float(np.max(np.abs(np.array(pred) - np.array(obs))))}


def outcomes(D, agg, ev, y, der, S):
    from kr import net as kn
    tr, va, te = (kd.idx(D, "random", p) for p in ("train", "val", "test"))
    Z = kp.linear_features(D, agg, tr)
    runs = {k: [s7.run_bandit(D, lambda: s7.LinearBandit(D, Z, kind, S), tr, y, te, ev, seed, S["checkpoints"], S["cohorts"])
                for seed in range(S["seeds"])] for k, kind in BANDITS.items()}
    parts = {k: s7.mean_parts([r["greedy"] for r in v]) for k, v in runs.items()}
    by_run = {k: [ev.point(r["greedy"])["long_view"] for r in v] for k, v in runs.items()}
    for name, source in TRANSFORMERS.items():
        fits = []
        for seed, run in enumerate(runs[source]):
            p, _ = kn.fit_predict(D, run["shown"], D.outcomes["long_view"], va, {"random_test": te}, loss="bce",
                                  summaries=True, name=f"{name} run {seed}", log=s7.log)
            fits.append(ev.parts(p["random_test"]))
        parts[name] = s7.mean_parts(fits); by_run[name] = [ev.point(f)["long_view"] for f in fits]
        s7.log(name, by_run[name])
    ref = ev.parts(np.load(der / s7.SUPERVISED[s7.REFERENCE]))
    pairs = [("linucb", "greedy_linear"), ("linucb", "uniform_then_linear"), ("linucb", "transformer_on_exposures_shown_at_random"),
             ("transformer_on_exposures_shown_at_random", "uniform_then_linear"),
             ("transformer_on_exposures_linucb_chose", "transformer_on_exposures_shown_at_random"),
             ("transformer_on_exposures_linucb_chose", "linucb")]
    return {"outcomes_seen": float(np.mean([r["seen"] for r in runs["linucb"]])), "runs": S["seeds"],
            "policy_value_top10pct": {k: ev.value(v) for k, v in parts.items()}, "by_run_top10pct_long_view": by_run,
            "difference_from_transformer": {k: ev.difference(v, ref) for k, v in parts.items()},
            "differences": {f"{a}_minus_{b}": ev.difference(parts[a], parts[b]) for a, b in pairs}}


def standard(D, agg, ev, y, der, S):
    ref = ev.parts(np.load(der / s7.SUPERVISED[s7.REFERENCE])); out = {}
    for name, options in VARIANTS.items():
        t0 = time.time(); keep = {}
        info, scores = s7.off_policy(D, agg, ev, S, y, der, dr_loss=True, keep=keep, **options)
        parts = {k: ev.parts(v) for k, v in scores.items()}
        tr_, te_ = keep["part"] == 0, keep["part"] == 2
        info["propensity"]["calibration_train_out_of_fold"] = calibration(keep["p_logged"][tr_], keep["p_draw"][tr_])
        info["propensity"]["calibration_test_users"] = calibration(keep["p_logged"][te_], keep["p_draw"][te_])
        info["propensity"]["weights_test_users"] = kp.weight_diagnostics(keep["weight"][te_], S["clip"])
        info["propensity"]["share_of_test_exposures_of_videos_never_in_train_standard_feed"] = float((keep["count_logged"][te_] < 0.5).mean())
        out[name] = {"options": options, "policy_value_top10pct": {k: ev.value(v) for k, v in parts.items()},
                     "difference_from_transformer": {k: ev.difference(v, ref) for k, v in parts.items()},
                     "difference_from_unweighted": {k: ev.difference(v, parts["standard_unweighted"]) for k, v in parts.items() if k != "standard_unweighted"},
                     "difference_from_step7": {k: ev.difference(parts[k], ev.parts(np.load(der / f"s7_{k}.npy"))) for k in parts if (der / f"s7_{k}.npy").exists()},
                     "standard_feed": info, "seconds": round(time.time() - t0)}
        s7.log(name, {k: round(v["long_view"]["estimate"], 4) for k, v in out[name]["policy_value_top10pct"].items()},
               {k: round(v["estimate"], 4) for k, v in info["showing_at_random"]["long_view"].items()})
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("data_dir"); ap.add_argument("--sample", default="pilot")
    ap.add_argument("--part", default=None, choices=["outcomes", "standard"]); a = ap.parse_args()
    der = ROOT / "derived" / a.sample; path = ROOT / "out" / a.sample / "step7_checks.json"; S = s7.SETTINGS
    D = kd.prepare(a.data_dir, a.sample); y = D.outcomes["long_view"].astype(np.float64)
    agg = kd.history_aggregates(D); te = kd.idx(D, "random", "test"); ev = s7.Evaluator(D, te)
    for part, run in (("outcomes", outcomes), ("standard", standard)):
        if a.part in (None, part):
            res = run(D, agg, ev, y, der, S)
            R = json.loads(path.read_text()) if path.exists() else {}
            R.update({"sample": a.sample, "seed": kp.SEED, "settings": S, "propensity_tree_limit": TREES,
                      "propensity_tree_limit_in_step7": s7.LGB["n_estimators"],
                      "test": {"users": int(len(ev.k)), "random_exposures": int(len(te)), "shown_top10pct": int(ev.k.sum())},
                      "same_number_of_outcomes" if part == "outcomes" else "standard_feed": res})
            path.write_text(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
