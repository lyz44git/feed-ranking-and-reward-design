"""Pilot of step 7 (pilot users only): choose the settings of the bandits before the plan is fixed.

Usage: python pilot/pilot_s7.py <KuaiRand-Pure/data>

For each setting the bandit is run on the pilot's train users (five seeds) and its learned policy is scored on the
pilot's test users: long-view rate of the top 10%. The settings tried are the ridge penalty on a video's intercept
(with every outcome of the train users, no bandit), the width of LinUCB's confidence bound, the scale of the Thompson
draws, and epsilon. The clip of the weights is not chosen on an outcome: the step reports the effective sample at
several clips.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "steps"))
import s7_policies as s7  # noqa: E402
from kr import data as kd, policy as kp  # noqa: E402


def main():
    D = kd.prepare(sys.argv[1], "pilot"); y = D.outcomes["long_view"].astype(np.float64)
    agg = kd.history_aggregates(D); tr, te = kd.idx(D, "random", "train"), kd.idx(D, "random", "test")
    ev = s7.Evaluator(D, te); Z = kp.linear_features(D, agg, tr)
    X = kp.tree_features(D, np.zeros(len(D.video_codes) + 1, np.float32), agg, np.arange(D.n))
    S0 = dict(s7.SETTINGS); res = {}
    lv = lambda sums: round(ev.point(sums)["long_view"], 4)

    def bandit(make, S):
        runs = [s7.run_bandit(D, make, tr, y, te, ev, seed, [S["cohorts"]], S["cohorts"]) for seed in range(S["seeds"])]
        return {"top10pct_long_view": lv(s7.mean_parts([r["greedy"] for r in runs])),
                "by_seed": [lv(r["greedy"]) for r in runs],
                "while_learning": round(float(np.mean([r["reward_while_learning"] for r in runs])), 4)}

    for rv in (1.0, 5.0, 20.0, 50.0):
        m = kp.HybridLinear(Z.shape[1], len(D.video_codes) + 1, 1.0, rv).update(Z[tr], D.vid[tr], y[tr]).solve()
        res[f"linear_all_outcomes ridge_video={rv}"] = lv(ev.parts(m.mean(Z[te], D.vid[te])))
        print(f"linear, all outcomes, ridge_video={rv}", res[f"linear_all_outcomes ridge_video={rv}"], flush=True)
    for rv in (1.0, 5.0, 20.0):
        for alpha in (0.0, 0.1, 0.3, 1.0):
            S = {**S0, "alpha": alpha, "ridge_video": rv}
            res[f"linucb ridge_video={rv} alpha={alpha}"] = bandit(lambda: s7.LinearBandit(D, Z, "linucb", S), S)
            print(f"linucb ridge_video={rv} alpha={alpha}", res[f"linucb ridge_video={rv} alpha={alpha}"], flush=True)
    for scale in (0.1, 0.3, 1.0):
        S = {**S0, "thompson_scale": scale}
        res[f"thompson scale={scale}"] = bandit(lambda: s7.LinearBandit(D, Z, "thompson", S), S)
        print(f"thompson scale={scale}", res[f"thompson scale={scale}"], flush=True)
    for eps in (0.0, 0.05, 0.1, 0.2, 1.0):
        res[f"trees epsilon={eps}"] = bandit(lambda: s7.TreeBandit(D, X, y, eps), S0)
        print(f"trees epsilon={eps}", res[f"trees epsilon={eps}"], flush=True)
    (ROOT / "out" / "pilot" / "pilot_s7.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
