"""Study B. Does the quality of the videos a user happens to draw at random change later activity?

Run:  python steps/b1_return.py --sample pilot|final
Treatment: value of the user's random draws, measured on the random exposures of users in other folds.
  (1) per draw, same day: what the user does after each random draw (later exposures, watch seconds, continuing);
  (2) per user-day, next day: activity on day t+1 against the summed quality of day t's draws, given the draw count;
  (3) low-value insertions: the same two designs with "draw is in the bottom fifth of video value" as treatment.
All estimates are reduced-form effects of the randomly drawn content; no effect of "watch experience" is estimated.
Activity means logged exposures to the 7,583 pool videos (the Pure release has nothing else).
Checks: placebo outcomes before the draw / on day t-1, balance on user covariates, sensitivity to conditioning on
the draw count, permutation of videos across draws within date. Writes out/<sample>/b1_return.json.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import cvlib as L
from a1_randomization import user_table

D0, D1 = 14, 29            # treatment days: 22 April .. 7 May (day index from 8 April), so that day t+1 is in the logs


def winsor(x, p=99):
    return np.minimum(x, np.percentile(x, p))


def center_by(x, g):
    _, c = np.unique(g, return_inverse=True)
    return x - (np.bincount(c, weights=x) / np.bincount(c))[c]


def reg(y, t, fes, cl):
    r = L.fe_ols(y, t, fes=fes, cluster=cl, names=["t"])
    b, se = r["coef"]["t"], r["se"]["t"]
    return {"coef": b, "se": se, "ci95": L.ci_normal(b, se), "t": b / se, "mde_80pct_power": 2.8 * se,
            "outcome_mean": float(np.mean(y)), "coef_pct_of_mean": 100 * b / float(np.mean(y)) if np.mean(y) != 0 else None,
            "mde_pct_of_mean": 100 * 2.8 * se / float(np.mean(y)) if np.mean(y) != 0 else None, "n": r["n"], "n_users": r["n_clusters"]}


def nbin(n):
    return np.where(n <= 30, n, np.where(n <= 50, 40, 60))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--sample", required=True); ap.add_argument("--perm", type=int, default=500)
    ap.add_argument("--quality", default="watch_s", choices=["watch_s", "long_view"])
    ap.add_argument("--no-unseen-adjustment", action="store_true"); ap.add_argument("--leave-one-out", action="store_true")
    a = ap.parse_args()
    ev, vid, us = L.load(a.sample)
    nV = len(vid)
    ev["play"] = ev.play_time_ms / 1000.0
    ev = ev.sort_values(["user_id", "time_ms", "video_id"]).reset_index(drop=True)

    # ---------- per-event same-day and session quantities from all logs
    ev = L.add_within_day(ev)
    ev["next_30m"] = (ev.next_gap_ms <= 30 * 60 * 1000).astype(float)

    # ---------- random draws and the quality of each drawn video, measured on other users
    rr_all = L.random_rows(ev)
    d_all = ev[rr_all]
    yq_all = d_all.play.to_numpy() if a.quality == "watch_s" else d_all.long_view.to_numpy().astype(float)
    if a.leave_one_out:        # sensitivity: leave-one-user-out instead of leave-fold-out
        q, k, mu, lookup, dui = L.loo_quality(d_all.user_id.to_numpy(), d_all.video_id.to_numpy(), yq_all, nV)
        fold_r = np.zeros(len(d_all), int)
        n_, s_, _ = L.group_sums(d_all.video_id.to_numpy(), yq_all, nV)
        Q = ((s_ + k * mu) / (n_ + k))[None, :]
        ufold_map = pd.Series(0, index=np.unique(ev.user_id.to_numpy()))
        qfun = lambda rows_dui, rows_fold, vids: lookup(rows_dui, vids)
    else:
        Q, fold_r, ufold, fusers, k = L.fold_quality(d_all.user_id.to_numpy(), d_all.video_id.to_numpy(), yq_all, nV)
        q = Q[fold_r, d_all.video_id.to_numpy()]
        dui = np.zeros(len(d_all), int)
        ufold_map = pd.Series(ufold, index=fusers)
        qfun = lambda rows_dui, rows_fold, vids: Q[rows_fold, vids]
    q_mean, q_sd = q.mean(), q.std()
    p20, p80 = np.percentile(q, 20), np.percentile(q, 80)
    # Random draws are taken from the videos the user has not seen yet (repeats are far rarer than uniform draws
    # with replacement would give), and videos already seen in the feed are better than average. Each draw's quality
    # is therefore measured relative to its expectation over the videos that user had not seen before the draw.
    ZV, LV = (Q - q_mean) / q_sd, (Q <= p20).astype(float)
    efold = ev.user_id.map(ufold_map).fillna(0).astype(int).to_numpy()
    first = (ev.groupby(["user_id", "video_id"]).cumcount() == 0).to_numpy().astype(float)
    vcol = ev.video_id.to_numpy(); ucol = ev.user_id.to_numpy()
    cs = lambda x: pd.Series(x).groupby(ucol, sort=False).cumsum().to_numpy() - x
    seen_n, seen_z, seen_l = cs(first), cs(first * ZV[efold, vcol]), cs(first * LV[efold, vcol])
    ev["exp_z"] = (ZV.sum(1)[efold] - seen_z) / (nV - seen_n); ev["exp_low"] = (LV.sum(1)[efold] - seen_l) / (nV - seen_n)
    ev["seen_n"] = seen_n; ev["repeat"] = 1 - first
    d = ev[rr_all].reset_index(drop=True)
    d["z_raw"] = (q - q_mean) / q_sd; d["low_raw"] = (q <= p20).astype(float)
    if a.no_unseen_adjustment:
        d["exp_z"] = 0.0; d["exp_low"] = 0.0
    d["z"] = d.z_raw - d.exp_z; d["low"] = d.low_raw - d.exp_low
    d["dui"] = dui; d["fold"] = fold_r
    repeat_rate, expected_repeat = float(d.repeat.mean()), float((d.seen_n / nV).mean())
    d = d[(d.day >= D0) & (d.day <= D1)].reset_index(drop=True)
    dui = d.dui.to_numpy(); exp_z, exp_low = d.exp_z.to_numpy(), d.exp_low.to_numpy(); dfold = d.fold.to_numpy()
    dvid, duser = d.video_id.to_numpy(), d.user_id.to_numpy()
    dday = d.day.to_numpy() * 10 + dfold                              # date x fold cell: used for centering and fixed effects
    res = {"sample": a.sample, "quality_measure": a.quality, "eb_prior_strength_k": k, "quality_sd_across_draws": float(q_sd),
           "bottom_quintile_cutoff": float(p20), "n_draws": int(len(d)), "n_users": int(d.user_id.nunique()),
           "mean_watch_s_low_value_draw": float(d.play[d.low_raw == 1].mean()), "mean_watch_s_other_draw": float(d.play[d.low_raw == 0].mean()),
           "share_draws_repeating_a_seen_video": repeat_rate, "share_expected_if_drawn_with_replacement": expected_repeat,
           "unseen_pool_adjustment": not a.no_unseen_adjustment,
           "quality_from": "leave-one-user-out" if a.leave_one_out else "other user folds (5 folds)"}

    # ---------- (1) per-draw, same-day outcomes
    d["order"] = d.groupby(["user_id", "day"]).cumcount()
    per_out = {"own_watch_s": d.play.to_numpy(), "own_long_view": d.long_view.to_numpy().astype(float),
               "later_exposures_same_day": winsor(d.after_n.to_numpy().astype(float)),
               "later_watch_s_same_day": winsor(d.after_w.to_numpy()),
               "continues_same_day": (d.after_n > 0).to_numpy().astype(float),
               "next_exposure_within_30min": d.next_30m.to_numpy(),
               "watch_s_from_draw_to_end_of_day_incl_draw": winsor((d.play + d.after_w).to_numpy()),
               "placebo_earlier_exposures_same_day": winsor(d.before_n.to_numpy().astype(float))}
    zc, lowc = center_by(d.z.to_numpy(), dday), center_by(d.low.to_numpy(), dday)
    res["per_draw"] = {"quality_sd": {}, "low_value": {}}
    for o, yv in per_out.items():
        res["per_draw"]["quality_sd"][o] = reg(yv, zc, [dday], duser)
        res["per_draw"]["low_value"][o] = reg(yv, lowc, [dday], duser)
    # first draw of the day only
    fd = (d.order == 0).to_numpy()
    res["first_draw_only"] = {"quality_sd": {o: reg(yv[fd], zc[fd], [dday[fd]], duser[fd]) for o, yv in per_out.items()},
                              "low_value": {o: reg(yv[fd], lowc[fd], [dday[fd]], duser[fd]) for o, yv in per_out.items()}}

    # ---------- (2) user-day panel, next-day outcomes
    d["zc"], d["lowc"] = zc, lowc
    ud = d.groupby(["user_id", "day"]).agg(N=("z", "size"), S=("zc", "sum"), Lc=("lowc", "sum"), L=("low_raw", "sum"), zbar=("z", "mean"),
                                           own_w=("play", "sum"), own_lv=("long_view", "sum"), z1=("zc", "first"), low1=("lowc", "first"), fold=("fold", "first")).reset_index()
    day_all = ev.groupby(["user_id", "day"]).agg(exp=("video_id", "size"), watch=("play", "sum"), longs=("long_view", "sum")).reset_index()
    for lag, nm in ((1, "next"), (-1, "prev"), (0, "same")):
        t = day_all.copy(); t["day"] = t.day - lag
        ud = ud.merge(t.rename(columns={"exp": f"exp_{nm}", "watch": f"watch_{nm}", "longs": f"longs_{nm}"}), on=["user_id", "day"], how="left")
    ud = ud.fillna(0.0)
    cl, day, N = ud.user_id.to_numpy(), ud.day.to_numpy() * 10 + ud.fold.to_numpy(), ud.N.to_numpy()
    def outcomes(nm):
        return {f"active_{nm}": (ud[f"exp_{nm}"] > 0).to_numpy().astype(float), f"log1p_exposures_{nm}": np.log1p(ud[f"exp_{nm}"].to_numpy()),
                f"exposures_{nm}": winsor(ud[f"exp_{nm}"].to_numpy()), f"watch_s_{nm}": winsor(ud[f"watch_{nm}"].to_numpy())}
    Y = {**outcomes("next"), **outcomes("prev")}
    Y["own_watch_s_on_draws_same_day"] = winsor(ud.own_w.to_numpy()); Y["watch_s_all_same_day"] = winsor(ud.watch_same.to_numpy())
    Y["exposures_all_same_day"] = winsor(ud.exp_same.to_numpy())
    res["user_day"] = {"n_user_days": int(len(ud)), "n_users": int(ud.user_id.nunique()), "mean_draws_per_user_day": float(N.mean()),
                       "share_active_next_day": float(Y["active_next"].mean()), "share_active_prev_day": float(Y["active_prev"].mean()),
                       "within_user_sd_active_next": float(L.demean_fe(Y["active_next"], [cl]).std()),
                       "sd_S": float(ud.S.std()), "sd_low_count_centered": float(ud.Lc.std()), "mean_low_count": float(ud.L.mean())}
    specs = {"date_fe+count_fe+user_fe (main)": lambda T: (T, [day, nbin(N), cl]), "date_fe+count_fe": lambda T: (T, [day, nbin(N)]),
             "date_fe only": lambda T: (T, [day]), "date_fe+user_fe": lambda T: (T, [day, cl])}
    treat = {"quality_sum_sd": ud.S.to_numpy(), "low_value_count": ud.Lc.to_numpy()}
    lagged = np.column_stack([Y["active_prev"], Y["log1p_exposures_prev"], np.log1p(ud.watch_prev.to_numpy())])
    res["next_day"] = {}
    for tn, T in treat.items():
        res["next_day"][tn] = {sn: {o: reg(yv, *sp(T), cl) for o, yv in Y.items()} for sn, sp in specs.items()}
        # controlling for the user's activity on day t-1 (only meaningful for outcomes after day t-1)
        res["next_day"][tn]["date_fe+count_fe+lagged_activity"] = {}
        for o, yv in Y.items():
            if o.endswith("_prev"):
                continue
            r = L.fe_ols(yv, np.column_stack([T, lagged]), fes=[day, nbin(N)], cluster=cl, names=["t", "l1", "l2", "l3"])
            b, se = r["coef"]["t"], r["se"]["t"]
            res["next_day"][tn]["date_fe+count_fe+lagged_activity"][o] = {
                "coef": b, "se": se, "ci95": L.ci_normal(b, se), "t": b / se, "mde_80pct_power": 2.8 * se, "outcome_mean": float(yv.mean()),
                "coef_pct_of_mean": 100 * b / float(yv.mean()), "mde_pct_of_mean": 100 * 2.8 * se / float(yv.mean()), "n": r["n"], "n_users": r["n_clusters"]}
    # treatment as a mean / share (given the count), and first draw only
    res["next_day"]["quality_mean_sd"] = {"date_fe+count_fe": {o: reg(yv, center_by(ud.zbar.to_numpy(), day), [day, nbin(N)], cl) for o, yv in Y.items()}}
    res["next_day"]["low_value_share"] = {"date_fe+count_fe": {o: reg(yv, ud.Lc.to_numpy() / N, [day, nbin(N)], cl) for o, yv in Y.items()}}
    res["next_day"]["first_draw_quality_sd"] = {"date_fe": {o: reg(yv, ud.z1.to_numpy(), [day], cl) for o, yv in Y.items()}}
    res["next_day"]["first_draw_low_value"] = {"date_fe": {o: reg(yv, ud.low1.to_numpy(), [day], cl) for o, yv in Y.items()}}

    # ---------- do effects on the short-run metric track effects on later activity, across randomized content groups?
    # Reduced form only: for each content group, the effect of drawing a video of that group (against all other
    # draws) on the watch seconds of the draw itself, and on later outcomes. No effect of "experience" is estimated.
    main_fes = [day, nbin(N), cl]
    S = ud.S.to_numpy()
    vgrp = L.add_video_groups(vid)
    tag_levels, tagc = np.unique(vgrp.g_tag.to_numpy(), return_inverse=True)
    quint = np.digitize(d.z_raw.to_numpy(), np.percentile(d.z_raw.to_numpy(), [20, 40, 60, 80]))
    assert (ud.user_id.to_numpy() == np.unique(np.column_stack([duser, d.day.to_numpy()]), axis=0)[:, 0]).all()
    track = {}
    for gname, codes, labels in (("value_quintile", quint, ["Q1 (lowest)", "Q2", "Q3", "Q4", "Q5 (highest)"]), ("tag", tagc[dvid], tag_levels.tolist())):
        rows = []
        for g_ in range(len(labels)):
            ind = center_by((codes == g_).astype(float), dday)
            r_short = reg(per_out["own_watch_s"], ind, [dday], duser)
            r_later = reg(per_out["later_watch_s_same_day"], ind, [dday], duser)
            r_total = reg(per_out["watch_s_from_draw_to_end_of_day_incl_draw"], ind, [dday], duser)
            T = pd.Series(ind).groupby([duser, d.day.to_numpy()], sort=True).sum().to_numpy()
            r_act = reg(Y["active_next"], T, main_fes, cl); r_exp = reg(Y["log1p_exposures_next"], T, main_fes, cl)
            rows.append({"group": labels[g_], "n_draws": int((codes == g_).sum()),
                         "short_run_own_watch_s": {k: r_short[k] for k in ("coef", "se", "ci95")},
                         "later_watch_s_same_day": {k: r_later[k] for k in ("coef", "se", "ci95")},
                         "watch_s_to_end_of_day_incl_draw": {k: r_total[k] for k in ("coef", "se", "ci95")},
                         "active_next": {k: r_act[k] for k in ("coef", "se", "ci95")},
                         "log1p_exposures_next": {k: r_exp[k] for k in ("coef", "se", "ci95")}})
        w = np.array([r["n_draws"] for r in rows], float); xs = np.array([r["short_run_own_watch_s"]["coef"] for r in rows])
        summ = {}
        for o in ("later_watch_s_same_day", "watch_s_to_end_of_day_incl_draw", "active_next", "log1p_exposures_next"):
            ys = np.array([r[o]["coef"] for r in rows]); xm, ym = np.average(xs, weights=w), np.average(ys, weights=w)
            cov = np.average((xs - xm) * (ys - ym), weights=w); vx = np.average((xs - xm) ** 2, weights=w); vy = np.average((ys - ym) ** 2, weights=w)
            summ[o] = {"weighted_corr_with_short_run_effect": float(cov / np.sqrt(vx * vy)), "weighted_slope_on_short_run_effect": float(cov / vx),
                       "groups_with_ci_excluding_zero": int(sum(r[o]["ci95"][0] * r[o]["ci95"][1] > 0 for r in rows)), "n_groups": len(rows)}
        summ["short_run_groups_with_ci_excluding_zero"] = int(sum(r["short_run_own_watch_s"]["ci95"][0] * r["short_run_own_watch_s"]["ci95"][1] > 0 for r in rows))
        track[gname] = {"groups": rows, "summary": summ}
    res["short_run_vs_later_by_content_group"] = track

    if a.quality == "watch_s" and not (a.leave_one_out or a.no_unseen_adjustment):
        d[["user_id", "day", "time_ms", "video_id", "fold", "zc", "lowc", "play", "order"]].to_parquet(L.CACHE / f"{a.sample}_b_draws.parquet")
        ud[["user_id", "day", "fold", "N", "S", "Lc"]].to_parquet(L.CACHE / f"{a.sample}_b_userdays.parquet")

    # ---------- balance of the treatments on user covariates
    X = user_table(ev, us)
    bal = {}
    for nm, T, fes, ids in (("user_day_quality_sum", S, [day, nbin(N)], cl), ("user_day_low_count", ud.Lc.to_numpy(), [day, nbin(N)], cl),
                            ("per_draw_quality", zc, [dday], duser), ("per_draw_low_value", lowc, [dday], duser)):
        Xr = X.reindex(ids).to_numpy(); ok = np.isfinite(Xr).all(1)
        r = L.fe_ols(T[ok], Xr[ok], fes=[f[ok] for f in fes], cluster=ids[ok])
        stat, df, p = L.wald(r["beta"], r["V"])
        bal[nm] = {"wald_chi2": stat, "df": df, "F": stat / df, "p": p, "n": r["n"]}
    res["balance"] = bal

    # ---------- randomization inference: permute videos across draws within date
    rng = np.random.default_rng(L.SEED + 21)
    order = np.argsort(dday, kind="stable"); starts = np.r_[0, np.flatnonzero(np.diff(dday[order])) + 1, len(dday)]
    ukey = d.user_id.to_numpy().astype(np.int64) * 100 + d.day.to_numpy()
    _, udi = np.unique(ukey, return_inverse=True)
    assert len(ud) == udi.max() + 1
    ri_ud_out = ["active_next", "log1p_exposures_next", "watch_s_next", "active_prev", "log1p_exposures_prev"]
    ri_pd_out = ["later_exposures_same_day", "later_watch_s_same_day", "continues_same_day", "next_exposure_within_30min",
                 "watch_s_from_draw_to_end_of_day_incl_draw", "placebo_earlier_exposures_same_day"]
    Yud = L.demean_fe(np.column_stack([Y[o] for o in ri_ud_out]), main_fes)
    Ypd = L.demean_fe(np.column_stack([per_out[o] for o in ri_pd_out]), [dday])
    def stats(zc_, lowc_):
        out = []
        for T in (np.bincount(udi, weights=zc_), np.bincount(udi, weights=lowc_)):
            Tr = L.demean_fe(T, main_fes)[:, 0]; out.append(Tr @ Yud / (Tr @ Tr))
        for T in (zc_, lowc_):
            out.append(T @ Ypd / (T @ T))                              # already centered by date
        return np.concatenate(out)
    obs = stats(zc, lowc)
    perm = np.empty((a.perm, len(obs)))
    for b in range(a.perm):
        vp = dvid.copy()
        for s0, s1 in zip(starts[:-1], starts[1:]):
            ix = order[s0:s1]; vp[ix] = dvid[ix][rng.permutation(len(ix))]
        qp = qfun(dui, dfold, vp)
        perm[b] = stats(center_by((qp - q_mean) / q_sd - exp_z, dday), center_by((qp <= p20).astype(float) - exp_low, dday))
    pvals = (1 + (np.abs(perm) >= np.abs(obs)).sum(0)) / (1 + a.perm)
    names = [f"user_day|{t}|{o}" for t in ("quality_sum_sd", "low_value_count") for o in ri_ud_out] + \
            [f"per_draw|{t}|{o}" for t in ("quality_sd", "low_value") for o in ri_pd_out]
    res["randomization_inference"] = {"permutations": a.perm, "tests": {n: {"coef": float(c), "p_two_sided": float(p), "permutation_sd": float(s)}
                                                                        for n, c, p, s in zip(names, obs, pvals, perm.std(0))}}
    L.save_json(res, "b1_return" + ("" if a.quality == "watch_s" else f"_{a.quality}") + ("_no_unseen_adjustment" if a.no_unseen_adjustment else "") + ("_leave_one_out" if a.leave_one_out else "") + ".json", a.sample)
    show = lambda r: f"{r['coef']:+.5f} (se {r['se']:.5f}, t {r['t']:+.2f}, mean {r['outcome_mean']:.3f}, mde% {r['mde_pct_of_mean']:.2f})"
    print(res["user_day"])
    for t in ("quality_sd", "low_value"):
        for o, r in res["per_draw"][t].items():
            print("per-draw", t, f"{o:36s}", show(r))
    for t in ("quality_sum_sd", "low_value_count"):
        for sn, d_ in res["next_day"][t].items():
            for o in ("active_next", "log1p_exposures_next", "watch_s_next", "active_prev", "log1p_exposures_prev", "watch_s_prev", "own_watch_s_on_draws_same_day", "exposures_all_same_day"):
                if o in d_:
                    print(t, f"{sn:34s} {o:32s}", show(d_[o]))
    print(res["balance"])
    for n, v in res["randomization_inference"]["tests"].items():
        print(n, round(v["coef"], 5), "p", round(v["p_two_sided"], 3))


if __name__ == "__main__":
    main()
