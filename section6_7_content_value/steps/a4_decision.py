"""Study A, step 4. A reallocation decision scored on held-out random exposures.

Run:  python steps/a4_decision.py --sample pilot|final      (after a3_adjust.py)
Rule: move a fixed share of exposures from the lowest-valued content to the highest-valued content, where the
ranking comes from the choosing users' data (feed log, adjusted feed log, or random exposures). The result is the
mean watch seconds of the held-out users' random exposures re-weighted to the new mix. It is a re-weighting of
measured outcomes under uniform random exposure, not a forecast of a deployed feed.
Writes out/<sample>/a4_decision.json.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import cvlib as L

SHARES = (0.05, 0.10, 0.20)
JK = 50


def value(score, n, s, share):
    base = n / n.sum()
    mu = np.where(n > 0, s / np.maximum(n, 1e-12), 0.0)
    return float(L.reallocate_fast(score, base, share) @ mu)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--sample", required=True); ap.add_argument("--boot", type=int, default=500)
    a = ap.parse_args()
    ev, vid, us = L.load(a.sample)
    adj = pd.read_parquet(L.CACHE / f"{a.sample}_adjusted_values.parquet")
    nV = len(vid); tagc = adj.tag_code.to_numpy(); nT = tagc.max() + 1
    first = np.unique(tagc, return_index=True)[1]
    r = ev[L.random_rows(ev)]
    y = r.play_time_ms.to_numpy() / 1000.0
    users, ui = np.unique(r.user_id.to_numpy(), return_inverse=True); U = len(users)
    parts = L.split_users(np.unique(ev.user_id.to_numpy()))
    held = np.array([parts[u] == "test" for u in users.tolist()])
    f = ev[L.feed_rows(ev, "all")]
    fu = np.clip(np.searchsorted(users, f.user_id.to_numpy()), 0, U - 1); fk = users[fu] == f.user_id.to_numpy()
    yf = f.play_time_ms.to_numpy() / 1000.0
    res = {"sample": a.sample, "outcome": "watch_s", "shares": list(SHARES), "bootstrap_draws": a.boot, "levels": {}}
    W = np.column_stack(list(L.cluster_boot_indices(U, a.boot, L.SEED + 5)))
    jk = L.jackknife_groups(U, JK)
    for lname, k, code_r, code_f, cols in (
            ("tag", nT, tagc[r.video_id.to_numpy()], tagc[f.video_id.to_numpy()], {c[4:]: adj[c].to_numpy()[first] for c in adj.columns if c.startswith("tag_") and c not in ("tag_code", "tag_n_feed_choose")}),
            ("video", nV, r.video_id.to_numpy(), f.video_id.to_numpy(), {c[6:]: adj[c].to_numpy() for c in adj.columns if c.startswith("video_") and c != "video_id"})):
        R = L.UnitSums(ui, code_r, y, U, k)
        F = L.UnitSums(fu[fk], code_f[fk], yf[fk], U, k)
        wH = held.astype(float)
        nH, sH, _ = R.stats(wH)
        base_val = float(sH.sum() / nH.sum())
        lev = {"n_units": int(k), "baseline_watch_s": base_val, "n_heldout_random_exposures": int(nH.sum()), "shares": {}}
        oracle = np.where(nH > 0, sH / np.maximum(nH, 1), 0)
        for sh in SHARES:
            d = {}
            for m, sc in cols.items():
                est = value(sc, nH, sH, sh)
                # interval over held-out users, holding the ranking chosen from the choosing users fixed
                bs = []
                for b in range(a.boot):
                    n_, s_, _ = R.stats(W[:, b] * wH)
                    bs.append(value(sc, n_, s_, sh) - s_.sum() / n_.sum())
                d[m] = {"watch_s": est, "gain_s": est - base_val, "gain_pct": 100 * (est / base_val - 1),
                        "gain_s_ci95_heldout_bootstrap": L.pct_ci(bs)}
            d["oracle_in_sample"] = {"watch_s": value(oracle, nH, sH, sh), "gain_s": value(oracle, nH, sH, sh) - base_val,
                                     "note": "ranking taken from the held-out outcomes themselves; an optimistic upper bound"}
            # random-minus-feed difference with the choice re-made in every delete-one-group jackknife sample
            def full(wt):
                wE = wt * (~held); wHh = wt * held
                rE = L.eb_shrink(*R.stats(wE))["post"]; fE = L.eb_shrink(*F.stats(wE))["post"]
                n_, s_, _ = R.stats(wHh)
                return value(rE, n_, s_, sh) - value(fE, n_, s_, sh)
            est = full(np.ones(U)); se = L.jackknife_se([full((jk != g).astype(float)) for g in range(JK)])
            d["random_minus_feed"] = {"gain_s": est, "se_jackknife_all_users": se, "ci95": L.ci_normal(est, se),
                                      "as_pct_of_baseline": 100 * est / base_val}
            if "naive" in d and "random" in d:
                gap = d["random"]["gain_s"] - d["naive"]["gain_s"]
                d["gap_closed_by_adjustment"] = {m: (d[m]["gain_s"] - d["naive"]["gain_s"]) / gap if gap != 0 else None
                                                 for m in cols if m not in ("naive", "random")}
            lev["shares"][str(sh)] = d
        res["levels"][lname] = lev
    L.save_json(res, "a4_decision.json", a.sample)
    for lname, lev in res["levels"].items():
        d = lev["shares"]["0.1"]
        print(lname, "baseline", round(lev["baseline_watch_s"], 3))
        for m, x in d.items():
            if "gain_s" in x:
                print(f"  {m:18s} gain {x['gain_s']:+.3f}s", x.get("gain_s_ci95_heldout_bootstrap", x.get("ci95", "")))
        print("  gap closed", {m: None if x is None else round(x, 2) for m, x in d["gap_closed_by_adjustment"].items()})


if __name__ == "__main__":
    main()
