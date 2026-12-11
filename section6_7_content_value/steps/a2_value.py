"""Study A, step 2. Value of videos and content groups under random exposure vs in the standard feed log.

Run:  python steps/a2_value.py --sample pilot|final
Writes out/<sample>/a2_value.json and cache/<sample>_video_values.parquet.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import cvlib as L

JK = 50
OUTCOMES = {"watch_s": lambda e: e.play_time_ms.to_numpy() / 1000.0, "long_view": lambda e: e.long_view.to_numpy().astype(float)}


def eb_from(st):
    return L.eb_shrink(*st)


def miss_share(sel, truth, elig, share=0.1):
    """Share of the top `share` by `sel` that is not in the top `share` by `truth`, among eligible units."""
    a = np.where(elig, sel, np.nan); b = np.where(elig, truth, np.nan)
    ta, tb = set(L.top_set(a, share).tolist()), set(L.top_set(b, share).tolist())
    return 1 - len(ta & tb) / len(ta)


def video_block(US, w, elig_min, half, part):
    """All video-level statistics for one set of user weights w (a bootstrap draw or all ones).
    US: dict of UnitSums for 'rand' and 'feed'. half: 0/1 user half; part: True for choosing users."""
    out = {}
    wA, wB = w * (half == 0), w * (half == 1)
    wE, wH = w * part, w * (~part)
    R, F = eb_from(US["rand"].stats(w)), eb_from(US["feed"].stats(w))
    nF = US["feed"].stats(w)[0]
    elig = nF >= elig_min
    out["n_eligible"] = int(elig.sum())
    out["spearman_feed_rand"] = L.spearman(np.where(elig, F["post"], np.nan), R["post"])
    out["top_decile_miss"] = miss_share(F["post"], R["post"], elig)
    # halves: reliability and the correlation corrected for sampling noise
    RA, RB = eb_from(US["rand"].stats(wA)), eb_from(US["rand"].stats(wB))
    FA, FB = eb_from(US["feed"].stats(wA)), eb_from(US["feed"].stats(wB))
    nFA, nFB = US["feed"].stats(wA)[0], US["feed"].stats(wB)[0]
    eh = (nFA >= elig_min / 2) & (nFB >= elig_min / 2) & np.isfinite(RA["raw"]) & np.isfinite(RB["raw"])
    pear = lambda a, b, m: float(np.corrcoef(a[m], b[m])[0, 1])
    rRR, rFF = pear(RA["raw"], RB["raw"], eh), pear(FA["raw"], FB["raw"], eh)
    rFR = 0.5 * (pear(FA["raw"], RB["raw"], eh) + pear(FB["raw"], RA["raw"], eh))
    out["split_half_r_rand"] = rRR; out["split_half_r_feed"] = rFF
    out["reliability_full_rand"] = 2 * rRR / (1 + rRR)            # Spearman-Brown
    out["reliability_full_feed"] = 2 * rFF / (1 + rFF)
    out["latent_corr_feed_rand"] = rFR / np.sqrt(rRR * rFF) if rRR > 0 and rFF > 0 else np.nan
    okr = np.isfinite(RA["raw"]) & np.isfinite(RB["raw"])
    out["split_half_spearman_rand_all_videos"] = L.spearman(np.where(okr, RA["raw"], np.nan), RB["raw"])
    out["split_half_top_decile_miss_rand"] = miss_share(RA["post"], RB["post"], eh)
    # choose on E, evaluate on H random exposures (raw held-out means are unbiased for a set chosen on E)
    RE, FE, RH = eb_from(US["rand"].stats(wE)), eb_from(US["feed"].stats(wE)), eb_from(US["rand"].stats(wH))
    nH, sH, _ = US["rand"].stats(wH)
    eE = (US["feed"].stats(wE)[0] >= elig_min) & (nH > 0)
    out["n_eligible_choose"] = int(eE.sum())
    out["spearman_feedE_randH"] = L.spearman(np.where(eE, FE["post"], np.nan), RH["raw"])
    out["spearman_randE_randH"] = L.spearman(np.where(eE, RE["post"], np.nan), RH["raw"])
    out["miss_feedE_vs_randH"] = miss_share(FE["post"], RH["post"], eE)
    out["miss_randE_vs_randH"] = miss_share(RE["post"], RH["post"], eE)
    tf = L.top_set(np.where(eE, FE["post"], np.nan)); tr = L.top_set(np.where(eE, RE["post"], np.nan))
    pooled = lambda ix: float(sH[ix].sum() / nH[ix].sum())
    out["heldout_value_top_decile_by_feed"] = pooled(tf)
    out["heldout_value_top_decile_by_rand"] = pooled(tr)
    out["heldout_value_all_eligible"] = pooled(np.flatnonzero(eE))
    out["heldout_value_gap_rand_minus_feed"] = out["heldout_value_top_decile_by_rand"] - out["heldout_value_top_decile_by_feed"]
    # levels
    nR, sR, _ = US["rand"].stats(w); nF_, sF, _ = US["feed"].stats(w)
    out["mean_rand"] = float(sR.sum() / nR.sum()); out["mean_feed"] = float(sF.sum() / nF_.sum())
    out["ratio_feed_over_rand"] = out["mean_feed"] / out["mean_rand"]
    return out, R, F


def group_block(GS, w):
    """Group-level means and relative indices for one set of user weights."""
    nR, sR, ssR = GS["rand"].stats(w); nF, sF, ssF = GS["feed"].stats(w)
    R, F = L.eb_shrink(nR, sR, ssR), L.eb_shrink(nF, sF, ssF)
    mR, mF = sR.sum() / nR.sum(), sF.sum() / nF.sum()
    return {"rand": R["post"], "feed": F["post"], "rel_rand": R["post"] / mR, "rel_feed": F["post"] / mF,
            "rel_gap": F["post"] / mF - R["post"] / mR, "abs_gap": F["post"] - R["post"],
            "dev_rand": R["post"] - mR, "dev_feed": F["post"] - mF, "n_rand": nR, "n_feed": nF,
            "spearman": L.spearman(F["post"], R["post"])}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--sample", required=True); ap.add_argument("--boot", type=int, default=500)
    a = ap.parse_args()
    ev, vid, us = L.load(a.sample)
    vid = L.add_video_groups(vid)
    nV = int(vid.video_id.max()) + 1
    assert (vid.video_id.to_numpy() == np.arange(nV)).all()
    users, ui = np.unique(ev.user_id.to_numpy(), return_inverse=True)
    U = len(users)
    parts = L.split_users(users)
    part = np.array([parts[u] in ("train", "val") for u in users.tolist()])
    half = np.random.default_rng(L.SEED + 1).integers(0, 2, U)
    elig_min = 10 if a.sample == "final" else 3
    rr = L.random_rows(ev)
    res = {"sample": a.sample, "n_users": U, "n_users_choose": int(part.sum()), "n_users_heldout": int((~part).sum()),
           "n_videos_pool": nV, "eligibility_min_feed_exposures": elig_min, "bootstrap_draws": a.boot, "jackknife_groups": JK, "configs": {}}
    values = pd.DataFrame({"video_id": np.arange(nV)})
    jk = L.jackknife_groups(U, JK)
    W = np.column_stack(list(L.cluster_boot_indices(U, a.boot, L.SEED + 2)))
    for window in ("all", "post"):
        fr = L.feed_rows(ev, window)
        for oname, ofun in OUTCOMES.items():
            y = ofun(ev); key = f"{oname}|feed_{window}"
            US = {"rand": L.UnitSums(ui[rr], ev.video_id.to_numpy()[rr], y[rr], U, nV),
                  "feed": L.UnitSums(ui[fr], ev.video_id.to_numpy()[fr], y[fr], U, nV)}
            pt, R, F = video_block(US, np.ones(U), elig_min, half, part)
            nR, nF = US["rand"].stats()[0], US["feed"].stats()[0]
            cfg = {"n_random_exposures": int(rr.sum()), "n_feed_exposures": int(fr.sum()),
                   "videos_with_random": int((nR > 0).sum()), "videos_with_feed": int((nF > 0).sum()),
                   "median_random_per_video": float(np.median(nR[nR > 0])), "median_feed_per_video": float(np.median(nF[nF > 0])),
                   "eb_rand": {k: R[k] for k in ("mu", "tau2", "sigma2")}, "eb_feed": {k: F[k] for k in ("mu", "tau2", "sigma2")},
                   "mean_shrink_weight_rand": float(R["shrink"][nR > 0].mean()), "mean_shrink_weight_feed": float(F["shrink"][nF > 0].mean()),
                   "video": {k: {"est": v} for k, v in pt.items()}}
            # eligibility sensitivity (point estimates)
            cfg["eligibility_sensitivity"] = {}
            for m in (1, elig_min, 3 * elig_min):
                p2, _, _ = video_block(US, np.ones(U), m, half, part)
                cfg["eligibility_sensitivity"][str(m)] = {k: p2[k] for k in ("n_eligible", "spearman_feed_rand", "top_decile_miss",
                                                          "latent_corr_feed_rand", "spearman_feedE_randH", "spearman_randE_randH",
                                                          "heldout_value_top_decile_by_feed", "heldout_value_top_decile_by_rand")}
            if not (window == "post" and oname == "long_view"):
                # video-level statistics compare noisy estimates, and a bootstrap resample is noisier than the sample
                # (it holds fewer distinct exposures), which biases correlations and overlaps downward. A
                # delete-one-group jackknife over users removes 2% of users at a time and avoids this.
                draws = [video_block(US, (jk != g).astype(float), elig_min, half, part)[0] for g in range(JK)]
                for k in pt:
                    se = L.jackknife_se([d[k] for d in draws])
                    cfg["video"][k]["se_jackknife"] = se; cfg["video"][k]["ci95"] = L.ci_normal(pt[k], se)
            # groups
            cfg["groups"] = {}
            for gname, gcol in L.GROUPINGS.items():
                levels, gc = np.unique(vid[gcol].to_numpy(), return_inverse=True)
                gcode = gc[ev.video_id.to_numpy()]
                GS = {"rand": L.UnitSums(ui[rr], gcode[rr], y[rr], U, len(levels)),
                      "feed": L.UnitSums(ui[fr], gcode[fr], y[fr], U, len(levels))}
                g0 = group_block(GS, np.ones(U))
                gd = [group_block(GS, W[:, b]) for b in range(a.boot)]
                ci = lambda k: np.array([L.pct_ci([d[k][j] for d in gd]) for j in range(len(levels))])
                rows = []
                cR, cF, cG = ci("dev_rand"), ci("dev_feed"), ci("rel_gap")
                for j, lv in enumerate(levels):
                    sr = np.sign(cR[j, 0]) if cR[j, 0] * cR[j, 1] > 0 else 0
                    sf = np.sign(cF[j, 0]) if cF[j, 0] * cF[j, 1] > 0 else 0
                    rows.append({"level": lv, "n_videos": int((gc == j).sum()), "n_rand": int(g0["n_rand"][j]), "n_feed": int(g0["n_feed"][j]),
                                 "value_rand": g0["rand"][j], "value_feed": g0["feed"][j],
                                 "rel_rand": g0["rel_rand"][j], "rel_feed": g0["rel_feed"][j],
                                 "rel_gap_feed_minus_rand": g0["rel_gap"][j], "rel_gap_ci95": cG[j].tolist(),
                                 "dev_rand_ci95": cR[j].tolist(), "dev_feed_ci95": cF[j].tolist(),
                                 "overstated": bool(cG[j, 0] > 0), "understated": bool(cG[j, 1] < 0),
                                 "flips": bool(sr * sf < 0)})
                cfg["groups"][gname] = {"levels": rows, "spearman_feed_rand": g0["spearman"],
                                        "spearman_ci95": L.pct_ci([d["spearman"] for d in gd]),
                                        "n_flips": int(sum(r["flips"] for r in rows)),
                                        "n_overstated": int(sum(r["overstated"] for r in rows)),
                                        "n_understated": int(sum(r["understated"] for r in rows))}
            res["configs"][key] = cfg
            for nm, st in (("rand", R), ("feed", F)):
                values[f"{oname}_{nm}_{window}_eb"] = st["post"]; values[f"{oname}_{nm}_{window}_raw"] = st["raw"]
            values[f"{oname}_n_rand"] = nR; values[f"{oname}_n_feed_{window}"] = nF
    values.to_parquet(L.CACHE / f"{a.sample}_video_values.parquet")
    L.save_json(res, "a2_value.json", a.sample)
    p = res["configs"]["watch_s|feed_all"]["video"]
    for k, v in p.items():
        print(f"{k:42s} {v['est']:.4f}  {v.get('ci95')}")
    for g, d in res["configs"]["watch_s|feed_all"]["groups"].items():
        print(g, "spearman", round(d["spearman_feed_rand"], 3), d["spearman_ci95"], "flips", d["n_flips"], "over", d["n_overstated"], "under", d["n_understated"])


if __name__ == "__main__":
    main()
