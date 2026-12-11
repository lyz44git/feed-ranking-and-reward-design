"""Study A, step 6 (addendum). How much of the feed-log / random gap is a different user mix?

Run:  python steps/a6_user_mix.py --sample pilot|final
The standard feed and the random exposures reach users in different proportions, at partly different dates. This step
re-weights the feed log so that every user counts as much as in the random exposures (and, separately, restricts the
feed log to the random exposures' dates), and reports what remains of the gap in watch seconds per exposure. What
remains still mixes the recommender's choice of videos for each user with differences in exposure context.
Writes out/<sample>/a6_user_mix.json.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import cvlib as L


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--sample", required=True); ap.add_argument("--boot", type=int, default=500)
    a = ap.parse_args()
    ev, vid, us = L.load(a.sample)
    vid = L.add_video_groups(vid)
    y = ev.play_time_ms.to_numpy() / 1000.0
    users, ui = np.unique(ev.user_id.to_numpy(), return_inverse=True); U = len(users)
    rr = L.random_rows(ev)
    res = {"sample": a.sample, "outcome": "watch_s", "bootstrap_draws": a.boot, "windows": {}}
    W = np.column_stack(list(L.cluster_boot_indices(U, a.boot, L.SEED + 41)))
    nR = np.bincount(ui[rr], minlength=U).astype(float); sR = np.bincount(ui[rr], weights=y[rr], minlength=U)
    tag_levels, tagc = np.unique(vid.g_tag.to_numpy(), return_inverse=True); nT = len(tag_levels)
    rowtag = tagc[ev.video_id.to_numpy()]
    for window in ("all", "post"):
        fr = L.feed_rows(ev, window)
        nF = np.bincount(ui[fr], minlength=U).astype(float); sF = np.bincount(ui[fr], weights=y[fr], minlength=U)
        both = (nR > 0) & (nF > 0)

        def stats(w):
            mr, mf = (w * sR).sum() / (w * nR).sum(), (w * sF).sum() / (w * nF).sum()
            wb = w * both
            mr_b = (wb * sR).sum() / (wb * nR).sum()
            # feed log with each user weighted by the user's number of random exposures
            mf_std = (wb * nR * sF / np.maximum(nF, 1)).sum() / (wb * nR).sum()
            return {"mean_random": mr, "mean_feed": mf, "gap": mf - mr, "mean_random_users_in_both": mr_b,
                    "mean_feed_standardized_to_random_user_mix": mf_std, "gap_standardized": mf_std - mr_b,
                    "share_of_gap_remaining_after_standardizing_user_mix": (mf_std - mr_b) / (mf - mr),
                    "ratio_feed_over_random": mf / mr, "ratio_standardized": mf_std / mr_b}
        pt = stats(np.ones(U)); bs = [stats(W[:, b]) for b in range(a.boot)]
        out = {k: {"est": v, "ci95": L.pct_ci([d[k] for d in bs])} for k, v in pt.items()}
        out["n_users_in_both_logs"] = int(both.sum()); out["n_users_random"] = int((nR > 0).sum()); out["n_users_feed"] = int((nF > 0).sum())
        out["share_of_random_exposures_from_users_in_both"] = float(nR[both].sum() / nR.sum())
        # tags: relative gap with the feed log standardized to the random user mix (user weight = n_random / n_feed)
        wrow = np.where(both[ui], nR[ui] / np.maximum(nF[ui], 1), 0.0)
        g_n = np.bincount(rowtag[fr], weights=wrow[fr], minlength=nT); g_s = np.bincount(rowtag[fr], weights=(wrow * y)[fr], minlength=nT)
        f_std = g_s / np.maximum(g_n, 1e-12); f_std_mean = g_s.sum() / g_n.sum()
        rb = rr & both[ui]
        r_n = np.bincount(rowtag[rb], minlength=nT); r_s = np.bincount(rowtag[rb], weights=y[rb], minlength=nT)
        r_m = r_s / np.maximum(r_n, 1); r_mean = r_s.sum() / r_n.sum()
        f_n = np.bincount(rowtag[fr], minlength=nT); f_s = np.bincount(rowtag[fr], weights=y[fr], minlength=nT)
        f_m = f_s / np.maximum(f_n, 1); f_mean = f_s.sum() / f_n.sum()
        gap_raw, gap_std = f_m / f_mean - r_m / r_mean, f_std / f_std_mean - r_m / r_mean
        okg = (f_n >= 200) & (r_n >= 200)
        out["tags"] = {"n_tags": int(okg.sum()),
                       "spearman_feed_vs_random": L.spearman(np.where(okg, f_m, np.nan), r_m),
                       "spearman_feed_standardized_vs_random": L.spearman(np.where(okg, f_std, np.nan), r_m),
                       "mean_abs_relative_gap_raw": float(np.abs(gap_raw[okg]).mean()),
                       "mean_abs_relative_gap_standardized": float(np.abs(gap_std[okg]).mean()),
                       "corr_relative_gap_raw_vs_standardized": float(np.corrcoef(gap_raw[okg], gap_std[okg])[0, 1]),
                       "levels": [{"tag": tag_levels[j], "rel_gap_raw": float(gap_raw[j]), "rel_gap_standardized": float(gap_std[j])} for j in np.flatnonzero(okg)]}
        res["windows"][f"feed_{window}"] = out
    L.save_json(res, "a6_user_mix.json", a.sample)
    for k, o in res["windows"].items():
        print(k, {m: (round(v["est"], 3), [round(x, 3) for x in v["ci95"]]) for m, v in o.items() if isinstance(v, dict) and "est" in v})
        print("   ", {m: v for m, v in o["tags"].items() if m != "levels"})


if __name__ == "__main__":
    main()
