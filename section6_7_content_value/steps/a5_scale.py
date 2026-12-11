"""Study A, step 5. Scale: how many random exposures per video are needed before randomized values beat the feed log?

Run:  python steps/a5_scale.py --sample pilot|final
Keeps at most k random exposures per video among the choosing users (a random subset), recomputes the shrunk values,
and scores the ranking on the held-out users' random exposures, next to the feed-log ranking (which stays fixed).
Also repeats the headline rank correlation on videos few users had already seen. Writes out/<sample>/a5_scale.json.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import cvlib as L

CAPS = (2, 5, 10, 20, 40, 80, None)
REPS = 10


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--sample", required=True)
    a = ap.parse_args()
    ev, vid, us = L.load(a.sample)
    nV = len(vid); elig_min = 10 if a.sample == "final" else 3
    y = ev.play_time_ms.to_numpy() / 1000.0; v = ev.video_id.to_numpy()
    rr, fr = L.random_rows(ev), L.feed_rows(ev, "all")
    ch, he = ev.choose.to_numpy(), ev.held.to_numpy()
    nH, sH, _ = L.group_sums(v[rr & he], y[rr & he], nV)
    nF, sF, ssF = L.group_sums(v[fr & ch], y[fr & ch], nV)
    feed = L.eb_shrink(nF, sF, ssF)["post"]
    elig = (nF >= elig_min) & (nH > 0)
    truth = np.where(nH > 0, sH / np.maximum(nH, 1), np.nan)

    def score(val):
        sel = np.where(elig, val, np.nan); top = L.top_set(sel, 0.1)
        return L.spearman(sel, truth), float(sH[top].sum() / nH[top].sum())
    f_rho, f_top = score(feed)
    res = {"sample": a.sample, "outcome": "watch_s", "n_eligible_videos": int(elig.sum()),
           "counts": {"random_exposures_all_users": int(rr.sum()), "random_exposures_choosing_users": int((rr & ch).sum()),
                      "random_exposures_heldout_users": int((rr & he).sum()), "feed_exposures_all_users": int(fr.sum()),
                      "feed_exposures_choosing_users": int((fr & ch).sum()),
                      "distinct_videos_random": int(len(np.unique(v[rr]))), "distinct_videos_feed": int(len(np.unique(v[fr]))),
                      "users": int(ev.user_id.nunique()),
                      "median_feed_exposures_per_eligible_video_choosing": float(np.median(nF[elig]))},
           "feed_log": {"spearman_with_heldout_random": f_rho, "heldout_value_top_decile": f_top},
           "heldout_value_all_eligible": float(sH[elig].sum() / nH[elig].sum()), "caps": {}}
    idx = np.flatnonzero(rr & ch); vi, yi = v[idx], y[idx]
    rng = np.random.default_rng(L.SEED + 31)
    for cap in CAPS:
        rhos, tops, sf, cov = [], [], [], []
        for _ in range(REPS if cap else 1):
            if cap:
                o = np.lexsort((rng.random(len(vi)), vi))
                rank = np.arange(len(o)) - np.r_[0, np.flatnonzero(np.diff(vi[o])) + 1][np.cumsum(np.r_[0, np.diff(vi[o]) != 0])]
                keep = o[rank < cap]
            else:
                keep = np.arange(len(vi))
            n, s, ss = L.group_sums(vi[keep], yi[keep], nV)
            val = L.eb_shrink(n, s, ss)["post"]
            r_, t_ = score(val); rhos.append(r_); tops.append(t_)
            sf.append(L.spearman(np.where(elig, feed, np.nan), val)); cov.append(int((n[elig] >= (cap or 1)).sum()))
        res["caps"][str(cap) if cap else "all"] = {
            "max_random_exposures_per_video": cap, "random_exposures_used": int(len(keep)),
            "eligible_videos_reaching_cap": int(np.mean(cov)),
            "spearman_with_heldout_random": float(np.mean(rhos)), "heldout_value_top_decile": float(np.mean(tops)),
            "heldout_value_top_decile_min_max_over_subsamples": [float(np.min(tops)), float(np.max(tops))],
            "spearman_feed_vs_random_estimate": float(np.mean(sf)),
            "top_decile_gap_random_minus_feed_s": float(np.mean(tops) - f_top), "beats_feed_log_on_top_decile": bool(np.mean(tops) > f_top),
            "beats_feed_log_on_spearman": bool(np.mean(rhos) > f_rho)}
    beat = [c for c in CAPS if c and res["caps"][str(c)]["beats_feed_log_on_top_decile"]]
    res["smallest_cap_beating_feed_log_top_decile"] = min(beat) if beat else None
    # videos that few users had already seen (random draws skip videos a user has seen)
    pen = ev.groupby("video_id").user_id.nunique().reindex(range(nV)).fillna(0).to_numpy() / ev.user_id.nunique()
    nR, sR, ssR = L.group_sums(v[rr], y[rr], nV); nFa, sFa, ssFa = L.group_sums(v[fr], y[fr], nV)
    R, F = L.eb_shrink(nR, sR, ssR)["post"], L.eb_shrink(nFa, sFa, ssFa)["post"]
    e_all = nFa >= elig_min
    res["low_penetration_sensitivity"] = {
        "spearman_feed_rand_all_eligible": L.spearman(np.where(e_all, F, np.nan), R), "n_all": int(e_all.sum()),
        "spearman_feed_rand_videos_seen_by_under_5pct_of_users": L.spearman(np.where(e_all & (pen < 0.05), F, np.nan), R),
        "n_under_5pct": int((e_all & (pen < 0.05)).sum())}
    L.save_json(res, "a5_scale.json", a.sample)
    print(res["counts"]); print("feed", res["feed_log"])
    for c, d in res["caps"].items():
        print(c, d["random_exposures_used"], round(d["spearman_with_heldout_random"], 3), round(d["heldout_value_top_decile"], 2), d["beats_feed_log_on_top_decile"])
    print(res["low_penetration_sensitivity"])


if __name__ == "__main__":
    main()
