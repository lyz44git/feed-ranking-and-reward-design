"""Study A, step 1. Is the video a user gets in a random exposure unrelated to who the user is?

Run:  python steps/a1_randomization.py --sample pilot|final
For each characteristic of the exposed video, regress it on user covariates (profile features and the user's
9-21 April standard-feed history) with date fixed effects and user-clustered errors, separately in the random
exposures and in the standard feed of the same dates (22 April-8 May). Writes out/<sample>/a1_randomization.json.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import cvlib as L


def user_table(ev, us):
    """User covariates: profile features plus pre-window (9-21 April) standard-feed history."""
    X = L.user_covariates(us)
    pre = ev[ev.src == "std_pre"]
    h = pre.groupby("user_id").agg(pre_n=("video_id", "size"), pre_watch=("play_time_ms", lambda s: s.mean() / 1000.0),
                                   pre_long=("long_view", "mean"))
    X = X.join(h)
    X["has_pre"] = X.pre_n.notna().astype(float)
    X["pre_n"] = np.log1p(X.pre_n.fillna(0)); X["pre_watch"] = X.pre_watch.fillna(0); X["pre_long"] = X.pre_long.fillna(0)
    X = X.loc[:, X.std() > 0]
    return (X - X.mean()) / X.std()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--sample", required=True); ap.add_argument("--perm", type=int, default=500)
    a = ap.parse_args()
    ev, vid, us = L.load(a.sample)
    vid = L.add_video_groups(vid)
    X = user_table(ev, us)
    nV = len(vid)
    rr = L.random_rows(ev); sr = L.feed_rows(ev, "post")
    # video characteristics
    top_tags = vid.g_tag.value_counts().index[:5].tolist()
    pre_cnt = np.bincount(ev.video_id[ev.src == "std_pre"], minlength=nV)
    V = pd.DataFrame({"log_duration": np.log1p(vid.dur_s.fillna(0).to_numpy()), "is_ad": (vid.video_type == "AD").astype(float).to_numpy(),
                      "log_pre_feed_exposures": np.log1p(pre_cnt)})
    for t in top_tags:
        V[f"tag_{t}"] = (vid.g_tag == t).astype(float).to_numpy()
    for t in ("LongImport", "Web"):
        V[f"upload_{t}"] = (vid.upload_type == t).astype(float).to_numpy()
    # randomized value of the video (watch seconds) measured on users in other folds (see cvlib.fold_quality)
    e_r = ev[rr]
    Q, fold_r, ufold, fusers, _ = L.fold_quality(e_r.user_id.to_numpy(), e_r.video_id.to_numpy(), e_r.play_time_ms.to_numpy() / 1000.0, nV)
    q_rows = Q[fold_r, e_r.video_id.to_numpy()]
    ufold_map = pd.Series(ufold, index=fusers)
    res = {"sample": a.sample, "n_user_covariates": int(X.shape[1]), "user_covariates": X.columns.tolist(), "logs": {}}
    for name, mask in (("random", rr), ("standard_same_dates", sr)):
        e = ev[mask]
        Xr = X.reindex(e.user_id.to_numpy()).to_numpy()
        ok = np.isfinite(Xr).all(1)
        dep = {c: V[c].to_numpy()[e.video_id.to_numpy()] for c in V.columns}
        if name == "random":
            dep["other_fold_random_watch_s"] = q_rows
        else:
            fo = e.user_id.map(ufold_map).to_numpy()
            q = np.full(len(e), np.nan); kn = np.isfinite(fo)
            q[kn] = Q[fo[kn].astype(int), e.video_id.to_numpy()[kn]]
            dep["other_fold_random_watch_s"] = q
        tests = {}
        for dname, d in dep.items():
            m = ok & np.isfinite(d)
            fe = e.day.to_numpy() * 10 + (e.user_id.map(ufold_map).fillna(0).astype(int).to_numpy() if dname.startswith("other_fold") else 0)
            r = L.fe_ols(d[m], Xr[m], fes=[fe[m]], cluster=e.user_id.to_numpy()[m])
            stat, df, p = L.wald(r["beta"], r["V"])
            fit = r["resid_x"] @ r["beta"]
            tests[dname] = {"wald_chi2": stat, "df": df, "F": stat / df, "p": p,
                            "partial_r2": float(1 - ((r["resid_y"] - fit) ** 2).sum() / (r["resid_y"] ** 2).sum()), "n": r["n"]}
        ps = np.array([t["p"] for t in tests.values()])
        res["logs"][name] = {"n_exposures": int(mask.sum()), "n_users": int(e.user_id.nunique()), "tests": tests,
                             "n_tests": len(ps), "min_p": float(ps.min()), "min_p_bonferroni": float(min(1, ps.min() * len(ps))),
                             "n_rejected_at_5pct_unadjusted": int((ps < 0.05).sum()), "median_F": float(np.median([t["F"] for t in tests.values()]))}
    # affinity: share of the user's 9-21 April exposures that had the same tag as the exposed video
    tagc = np.unique(vid.g_tag.to_numpy(), return_inverse=True)[1]
    pre = ev[ev.src == "std_pre"]
    pu, pui = np.unique(pre.user_id.to_numpy(), return_inverse=True)
    A = np.zeros((len(pu), tagc.max() + 1)); np.add.at(A, (pui, tagc[pre.video_id.to_numpy()]), 1)
    npre = A.sum(1); A = A / npre[:, None]
    rng = np.random.default_rng(L.SEED + 3)
    res["affinity"] = {}
    for name, mask in (("random", rr), ("standard_same_dates", sr)):
        e = ev[mask]
        pos = np.clip(np.searchsorted(pu, e.user_id.to_numpy()), 0, len(pu) - 1)
        keep = (pu[pos] == e.user_id.to_numpy()) & (npre[pos] >= 20)
        pos, v, day = pos[keep], e.video_id.to_numpy()[keep], e.day.to_numpy()[keep]
        obs = float(A[pos, tagc[v]].mean())
        order = np.argsort(day, kind="stable"); starts = np.r_[0, np.flatnonzero(np.diff(day[order])) + 1, len(day)]
        perm_stats = []
        for _ in range(a.perm):
            vp = v.copy()
            for s0, s1 in zip(starts[:-1], starts[1:]):
                ix = order[s0:s1]; vp[ix] = v[ix][rng.permutation(len(ix))]
            perm_stats.append(A[pos, tagc[vp]].mean())
        ps_ = np.array(perm_stats)
        res["affinity"][name] = {"n_exposures": int(keep.sum()), "observed_mean_same_tag_share": obs,
                                 "permutation_mean": float(ps_.mean()), "permutation_sd": float(ps_.std()),
                                 "z": float((obs - ps_.mean()) / ps_.std()),
                                 "p_two_sided": float((1 + (np.abs(ps_ - ps_.mean()) >= abs(obs - ps_.mean())).sum()) / (1 + a.perm)),
                                 "ratio_observed_over_permuted": obs / float(ps_.mean())}
    # are random draws taken without repeats?
    es = ev.sort_values(["user_id", "time_ms", "video_id"])
    rep = (es.groupby(["user_id", "video_id"]).cumcount() > 0).to_numpy(); nb = es.groupby("user_id").cumcount().to_numpy()
    m_r = L.random_rows(es); m_s = L.feed_rows(es, "post")
    res["repeats"] = {"share_random_draws_of_a_video_seen_before": float(rep[m_r].mean()),
                      "share_expected_if_uniform_with_replacement": float((nb[m_r] / nV).mean()),
                      "share_standard_exposures_of_a_video_seen_before": float(rep[m_s].mean())}
    pen = ev.groupby("video_id").user_id.nunique().reindex(range(nV)).fillna(0).to_numpy() / ev.user_id.nunique()
    res["repeats"]["share_of_users_exposed_per_video"] = {"mean": float(pen.mean()), "p90": float(np.percentile(pen, 90)), "p99": float(np.percentile(pen, 99)), "max": float(pen.max())}
    # uniformity over the pool
    cnt = np.bincount(ev.video_id[rr], minlength=nV).astype(float)
    exp_ = cnt.sum() / nV
    stat = float(((cnt - exp_) ** 2 / exp_).sum())
    std_cnt = np.bincount(ev.video_id[sr], minlength=nV).astype(float)
    res["uniformity"] = {"expected_per_video": exp_, "chi2": stat, "df": nV - 1, "p": float(chi2.sf(stat, nV - 1)),
                         "videos_with_zero": int((cnt == 0).sum()), "videos_below_half_expected": int((cnt < exp_ / 2).sum()),
                         "chi2_excluding_below_half": None,
                         "cv_random_counts": float(cnt.std() / cnt.mean()), "cv_standard_counts": float(std_cnt.std() / std_cnt.mean()),
                         "spearman_random_count_vs_pre_feed_count": L.spearman(cnt, pre_cnt),
                         "spearman_standard_count_vs_pre_feed_count": L.spearman(std_cnt, pre_cnt)}
    keepv = cnt >= exp_ / 2; e2 = cnt[keepv].sum() / keepv.sum(); st2 = float(((cnt[keepv] - e2) ** 2 / e2).sum())
    res["uniformity"]["chi2_excluding_below_half"] = {"chi2": st2, "df": int(keepv.sum() - 1), "p": float(chi2.sf(st2, keepv.sum() - 1))}
    r_, s_ = res["logs"]["random"], res["logs"]["standard_same_dates"]
    res["verdict"] = {"random_min_p_bonferroni": r_["min_p_bonferroni"], "random_affinity_p": res["affinity"]["random"]["p_two_sided"],
                      "passes": bool(r_["min_p_bonferroni"] > 0.05 and res["affinity"]["random"]["p_two_sided"] > 0.05),
                      "median_F_random": r_["median_F"], "median_F_standard": s_["median_F"]}
    L.save_json(res, "a1_randomization.json", a.sample)
    for name in res["logs"]:
        print(name, {k: (round(t["F"], 2), round(t["p"], 4)) for k, t in res["logs"][name]["tests"].items()})
    print(res["affinity"]); print(res["uniformity"]); print(res["verdict"])


if __name__ == "__main__":
    main()
