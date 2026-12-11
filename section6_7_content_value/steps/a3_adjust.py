"""Study A, step 3. Can adjusting the standard feed log recover the randomized ranking?

Run:  python steps/a3_adjust.py --sample pilot|final
Uses only the choosing users' standard-feed exposures to build adjusted values of each video and each tag
(regression on user covariates, user fixed effects, inverse-propensity weights, doubly robust), then scores every
method against the held-out users' random exposures. Outcome: watch seconds.
Writes out/<sample>/a3_adjust.json and cache/<sample>_adjusted_values.parquet.
"""
import argparse
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import cvlib as L

LGB = dict(n_estimators=300, learning_rate=0.05, num_leaves=63, min_child_samples=50, subsample=0.8, subsample_freq=1,
           colsample_bytree=0.8, verbose=-1, n_jobs=16, random_state=L.SEED)
JK = 50


def shrink_weighted(unit, y, w, k):
    """Hajek weighted mean of y per unit, shrunk by empirical Bayes using the effective sample size."""
    sw = np.bincount(unit, weights=w, minlength=k); sw2 = np.bincount(unit, weights=w * w, minlength=k)
    m = np.bincount(unit, weights=w * y, minlength=k) / np.maximum(sw, 1e-12)
    v = np.bincount(unit, weights=w * (y - m[unit]) ** 2, minlength=k) / np.maximum(sw, 1e-12)
    neff = np.where(sw > 0, sw ** 2 / np.maximum(sw2, 1e-12), 0.0)
    eb = L.eb_shrink(neff, neff * m, neff * (v + m ** 2))
    return eb["post"], np.where(sw > 0, m, np.nan)


def twfe(y, ui, unit, n_u, k, iters=200):
    """Two-way fixed effects y = a_user + b_unit + e by Gauss-Seidel. Returns b (unit effects, plus mean user effect)."""
    a = np.zeros(n_u); b = np.zeros(k)
    cu = np.maximum(np.bincount(ui, minlength=n_u), 1); cv = np.maximum(np.bincount(unit, minlength=k), 1)
    for _ in range(iters):
        b_old = b.copy()
        a = np.bincount(ui, weights=y - b[unit], minlength=n_u) / cu
        b = np.bincount(unit, weights=y - a[ui], minlength=k) / cv
        if np.abs(b - b_old).max() < 1e-7:
            break
    return b + a[ui].mean(), y - a[ui] - b[unit]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--sample", required=True)
    a = ap.parse_args()
    ev, vid, us = L.load(a.sample)
    vid = L.add_video_groups(vid)
    nV = len(vid)
    elig_min = 10 if a.sample == "final" else 3
    rng = np.random.default_rng(L.SEED + 11)
    tag_levels, tagc = np.unique(vid.g_tag.to_numpy(), return_inverse=True)
    durc = np.digitize(vid.dur_s.fillna(0).to_numpy(), L.DUR_EDGES)
    Zv = np.column_stack([tagc, durc, np.log1p(vid.dur_s.fillna(0).to_numpy()),
                          np.unique(vid.g_upload.to_numpy(), return_inverse=True)[1], (vid.video_type == "AD").to_numpy().astype(float),
                          np.unique(vid.g_music.to_numpy(), return_inverse=True)[1]]).astype(float)
    nT, nD = len(tag_levels), 5

    # ---- choosing users' standard feed (main tab, 9 Apr-8 May)
    f = ev[L.feed_rows(ev, "all") & ev.choose.to_numpy()].reset_index(drop=True)
    y = f.play_time_ms.to_numpy() / 1000.0
    v = f.video_id.to_numpy()
    users, ui = np.unique(f.user_id.to_numpy(), return_inverse=True); nU = len(users)
    Xu = L.user_covariates(us).reindex(users).to_numpy()
    half = rng.integers(0, 2, len(f))                                 # each row's features come from the user's other rows
    fold = rng.integers(0, 5, nU)[ui]

    def user_stats(mask):
        n = np.bincount(ui[mask], minlength=nU).astype(float)
        mw = np.bincount(ui[mask], weights=y[mask], minlength=nU) / np.maximum(n, 1)
        T = np.zeros((nU, nT)); np.add.at(T, (ui[mask], tagc[v[mask]]), 1)
        D = np.zeros((nU, nD)); np.add.at(D, (ui[mask], durc[v[mask]]), 1)
        return n, np.where(n > 0, mw, np.nan), T / np.maximum(n, 1)[:, None], D / np.maximum(n, 1)[:, None]
    st = [user_stats(half == 0), user_stats(half == 1)]
    st_all = user_stats(np.ones(len(f), bool))

    def features(ui_, v_, src):
        """src: array of 0/1 = which half's user statistics to use, or None = all of the user's rows."""
        if src is None:
            n, mw, T, D = st_all
            n_, mw_, at, ad = n[ui_], mw[ui_], T[ui_, tagc[v_]], D[ui_, durc[v_]]
        else:
            n_ = np.where(src == 0, st[0][0][ui_], st[1][0][ui_]); mw_ = np.where(src == 0, st[0][1][ui_], st[1][1][ui_])
            at = np.where(src == 0, st[0][2][ui_, tagc[v_]], st[1][2][ui_, tagc[v_]])
            ad = np.where(src == 0, st[0][3][ui_, durc[v_]], st[1][3][ui_, durc[v_]])
            at = np.where(n_ > 0, at, np.nan); ad = np.where(n_ > 0, ad, np.nan)
        return np.column_stack([Xu[ui_], np.log1p(n_), mw_, at, ad, Zv[v_]])
    other = 1 - half
    X = features(ui, v, other)
    n_x = Xu.shape[1]
    cat_idx = [n_x + 4, n_x + 5, n_x + 7, n_x + 9]

    # ---- propensity by a density-ratio classifier: real (user, video) pairs vs the same users with shuffled videos
    v_fake = v[rng.permutation(len(v))]
    X_fake = features(ui, v_fake, other)
    odds = np.zeros(len(f)); m_cf = np.zeros(len(f))
    for k in range(5):
        tr, te = fold != k, fold == k
        clf = lgb.LGBMClassifier(**LGB).fit(np.vstack([X[tr], X_fake[tr]]), np.r_[np.ones(tr.sum()), np.zeros(tr.sum())], categorical_feature=cat_idx)
        p = np.clip(clf.predict_proba(X[te])[:, 1], 1e-3, 1 - 1e-3)
        odds[te] = p / (1 - p)
        reg = lgb.LGBMRegressor(**LGB).fit(X[tr], y[tr], categorical_feature=cat_idx)
        m_cf[te] = reg.predict(X[te])
    w = 1 / odds
    w = np.minimum(w, np.quantile(w, 0.99))
    # direct term of the doubly robust estimator: mean prediction of each video for a sample of users
    reg_full = lgb.LGBMRegressor(**LGB).fit(X, y, categorical_feature=cat_idx)
    P = 300 if a.sample == "final" else 200
    pop = ui[rng.integers(0, len(f), P)]                              # users drawn in proportion to feed activity
    direct = np.zeros(nV)
    for u_ in pop:
        direct += reg_full.predict(features(np.full(nV, u_), np.arange(nV), None))
    direct /= P

    # ---- regression on user covariates with unit fixed effects, evaluated at the population-average covariates
    Xr = np.nan_to_num(X[:, :n_x + 4], nan=0.0)
    Xr = np.column_stack([Xr, np.isnan(X[:, n_x + 1]).astype(float)])
    pop_rows = rng.integers(0, len(f), 20000)
    def reg_cov(unit, k):
        Z = L.demean_fe(np.column_stack([y, Xr]), [unit])
        beta = np.linalg.lstsq(Z[:, 1:], Z[:, 0], rcond=None)[0]
        r = y - Xr @ beta
        # population covariates: a random feed-active user paired with each unit's own tag / duration affinity is
        # approximated by the average covariates over feed rows with videos shuffled across users
        Xp = features(ui[pop_rows], v[rng.permutation(len(f))[:len(pop_rows)]], other[pop_rows])[:, :n_x + 4]
        Xp = np.column_stack([np.nan_to_num(Xp, nan=0.0), np.isnan(Xp[:, n_x + 1]).astype(float)])
        n, s, ss = L.group_sums(unit, r, k)
        return L.eb_shrink(n, s, ss)["post"] + float((Xp @ beta).mean())

    def all_methods(unit, k, direct_unit):
        n, s, ss = L.group_sums(unit, y, k)
        out = {"naive": L.eb_shrink(n, s, ss)["post"], "reg_cov": reg_cov(unit, k)}
        b, resid = twfe(y, ui, unit, nU, k)
        nb = np.bincount(unit, minlength=k).astype(float)
        eb = L.eb_shrink(nb, nb * b, nb * (b ** 2) + np.bincount(unit, weights=resid ** 2, minlength=k))
        out["user_fe"] = eb["post"]
        out["ipw"] = shrink_weighted(unit, y, w, k)[0]
        res_post, _ = shrink_weighted(unit, y - m_cf, w, k)
        out["dr"] = direct_unit + res_post
        return out, n

    vals_v, n_feed_v = all_methods(v, nV, direct)
    # tag level; the doubly robust direct term averages over the feed's own mix of videos within the tag
    cnt_v = np.bincount(v, minlength=nV).astype(float)
    direct_tag = np.bincount(tagc, weights=direct * cnt_v, minlength=nT) / np.maximum(np.bincount(tagc, weights=cnt_v, minlength=nT), 1)
    vals_t, n_feed_t = all_methods(tagc[v], nT, direct_tag)
    # equal weight per video within a tag (removes the feed's choice of which videos of a tag to show)
    wv = 1 / cnt_v[v]
    vals_t["naive_eqv"] = shrink_weighted(tagc[v], y, wv, nT)[0]
    direct_tag_u = np.bincount(tagc, weights=direct, minlength=nT) / np.bincount(tagc, minlength=nT)
    vals_t["dr_eqv"] = direct_tag_u + shrink_weighted(tagc[v], y - m_cf, w * wv, nT)[0]

    # ---- random-exposure benchmarks: choosing users (what randomization gives) and held-out users (the yardstick)
    r = ev[L.random_rows(ev)]
    yr = r.play_time_ms.to_numpy() / 1000.0
    rc, rh = r.choose.to_numpy(), r.held.to_numpy()
    ebv = L.eb_shrink(*L.group_sums(r.video_id.to_numpy()[rc], yr[rc], nV)); vals_v["random"] = ebv["post"]
    ebt = L.eb_shrink(*L.group_sums(tagc[r.video_id.to_numpy()[rc]], yr[rc], nT)); vals_t["random"] = ebt["post"]
    hu, hui = np.unique(r.user_id.to_numpy()[rh], return_inverse=True)
    HV = L.UnitSums(hui, r.video_id.to_numpy()[rh], yr[rh], len(hu), nV)
    HT = L.UnitSums(hui, tagc[r.video_id.to_numpy()[rh]], yr[rh], len(hu), nT)
    jk = L.jackknife_groups(len(hu), JK)

    def score(vals, H, n_feed, wts):
        nH, sH, _ = H.stats(wts)
        elig = (n_feed >= elig_min) & (nH > 0)
        truth = np.where(nH > 0, sH / np.maximum(nH, 1e-12), np.nan)
        o = {}
        for mname, val in vals.items():
            sel = np.where(elig, val, np.nan)
            top = L.top_set(sel, 0.1)
            o[mname] = {"spearman_with_heldout_random": L.spearman(sel, truth),
                        "heldout_value_top_decile": float(sH[top].sum() / nH[top].sum())}
        o["_all"] = float(sH[elig].sum() / nH[elig].sum()); o["_n"] = int(elig.sum())
        return o

    def gap_closed(sc, metric):
        base, ref = sc["naive"][metric], sc["random"][metric]
        return {m: (sc[m][metric] - base) / (ref - base) for m in sc if not m.startswith("_") and m not in ("naive", "random")}

    res = {"sample": a.sample, "outcome": "watch_s", "n_feed_rows_choose": int(len(f)), "n_users_choose_with_feed": int(nU),
           "n_users_heldout": int(len(hu)), "eligibility_min_feed_exposures": elig_min,
           "weights": {"p99_cap": float(w.max()), "mean": float(w.mean()), "effective_sample_share": float(w.sum() ** 2 / (w ** 2).sum() / len(w))},
           "levels": {}}
    for lname, vals, H, n_feed in (("video", vals_v, HV, n_feed_v), ("tag", vals_t, HT, n_feed_t)):
        pt = score(vals, H, n_feed, np.ones(len(hu)))
        dr_ = [score(vals, H, n_feed, (jk != g).astype(float)) for g in range(JK)]
        lev = {"n_units_eligible": pt["_n"], "heldout_value_all_eligible": pt["_all"], "methods": {}, "gap_closed": {}}
        for m in vals:
            lev["methods"][m] = {}
            for met in ("spearman_with_heldout_random", "heldout_value_top_decile"):
                se = L.jackknife_se([d[m][met] for d in dr_])
                lev["methods"][m][met] = {"est": pt[m][met], "se_jackknife_heldout_users": se, "ci95": L.ci_normal(pt[m][met], se)}
        for met in ("spearman_with_heldout_random", "heldout_value_top_decile"):
            g0 = gap_closed(pt, met); gj = [gap_closed(d, met) for d in dr_]
            lev["gap_closed"][met] = {m: {"est": g0[m], "ci95": L.ci_normal(g0[m], L.jackknife_se([d[m] for d in gj]))} for m in g0}
        res["levels"][lname] = lev
    L.save_json(res, "a3_adjust.json", a.sample)
    out = pd.DataFrame({"video_id": np.arange(nV), "tag_code": tagc, "n_feed_choose": n_feed_v})
    for m, val in vals_v.items():
        out[f"video_{m}"] = val
    for m, val in vals_t.items():
        out[f"tag_{m}"] = val[tagc]
    out["tag_n_feed_choose"] = n_feed_t[tagc]
    out.to_parquet(L.CACHE / f"{a.sample}_adjusted_values.parquet")
    for lname, lev in res["levels"].items():
        print(lname, lev["n_units_eligible"], "all", round(lev["heldout_value_all_eligible"], 2))
        for m, d in lev["methods"].items():
            print(f"  {m:10s} rho {d['spearman_with_heldout_random']['est']:.3f}  top-decile value {d['heldout_value_top_decile']['est']:.2f}")
        print("  gap closed:", {met: {m: round(x["est"], 2) for m, x in g.items()} for met, g in lev["gap_closed"].items()})


if __name__ == "__main__":
    main()
