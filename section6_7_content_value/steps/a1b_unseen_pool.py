"""Study A, step 1b (added after the final run of step 1; see design/deviations.md). Not in the plan.

Run:  python steps/a1b_unseen_pool.py --sample pilot|final
Step 1 found small but statistically detectable departures from "the drawn video is unrelated to the user". Random
draws almost never repeat a video the user has already seen, so a draw is uniform over the user's UNSEEN videos at
best. This step repeats the tests after subtracting, from each characteristic of the drawn video, its mean over the
videos that user had not seen before the draw. If the departures come only from skipping seen videos, they vanish.
Writes out/<sample>/a1b_unseen_pool.json.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import cvlib as L
from a1_randomization import user_table


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--sample", required=True); ap.add_argument("--perm", type=int, default=500)
    a = ap.parse_args()
    ev, vid, us = L.load(a.sample)
    vid = L.add_video_groups(vid); nV = len(vid)
    X = user_table(ev, us)
    ev = ev.sort_values(["user_id", "time_ms", "video_id"]).reset_index(drop=True)
    rr = L.random_rows(ev)
    # the pool a draw can come from: videos with any random exposure in the sample
    in_pool = np.bincount(ev.video_id[rr], minlength=nV) > 0
    top_tags = vid.g_tag.value_counts().index[:5].tolist()
    pre_cnt = np.bincount(ev.video_id[ev.src == "std_pre"], minlength=nV)
    V = {"log_duration": np.log1p(vid.dur_s.fillna(0).to_numpy()), "is_ad": (vid.video_type == "AD").astype(float).to_numpy(),
         "log_pre_feed_exposures": np.log1p(pre_cnt).astype(float)}
    for t in top_tags:
        V[f"tag_{t}"] = (vid.g_tag == t).astype(float).to_numpy()
    for t in ("LongImport", "Web"):
        V[f"upload_{t}"] = (vid.upload_type == t).astype(float).to_numpy()
    e_r = ev[rr]
    Q, fold_r, ufold, fusers, _ = L.fold_quality(e_r.user_id.to_numpy(), e_r.video_id.to_numpy(), e_r.play_time_ms.to_numpy() / 1000.0, nV)
    ufold_map = pd.Series(ufold, index=fusers)
    efold = ev.user_id.map(ufold_map).fillna(0).astype(int).to_numpy()
    first = ((ev.groupby(["user_id", "video_id"]).cumcount() == 0).to_numpy() & in_pool[ev.video_id.to_numpy()]).astype(float)
    ucol, vcol = ev.user_id.to_numpy(), ev.video_id.to_numpy()
    cs = lambda x: pd.Series(x).groupby(ucol, sort=False).cumsum().to_numpy() - x
    seen_n = cs(first)
    npool = in_pool.sum()
    res = {"sample": a.sample, "pool_size": int(npool), "tests": {}}
    Xr = X.reindex(ucol[rr]).to_numpy(); ok = np.isfinite(Xr).all(1)
    day = ev.day.to_numpy()[rr]
    for name in list(V) + ["other_fold_random_watch_s"]:
        if name == "other_fold_random_watch_s":
            val_rows = Q[efold, vcol]; tot = (Q * in_pool[None, :]).sum(1)[efold]; fe = day * 10 + efold[rr]
        else:
            val_rows = V[name][vcol]; tot = (V[name] * in_pool).sum(); fe = day
        expect = (tot - cs(first * val_rows)) / (npool - seen_n)
        out = {}
        for lab, dep in (("raw", val_rows[rr]), ("minus_unseen_pool_mean", (val_rows - expect)[rr])):
            r = L.fe_ols(dep[ok], Xr[ok], fes=[fe[ok]], cluster=ucol[rr][ok])
            stat, df, p = L.wald(r["beta"], r["V"])
            out[lab] = {"F": stat / df, "p": p, "df": df}
        res["tests"][name] = out
    for lab in ("raw", "minus_unseen_pool_mean"):
        ps = np.array([t[lab]["p"] for t in res["tests"].values()])
        res[f"min_p_bonferroni_{lab}"] = float(min(1, ps.min() * len(ps)))
        res[f"median_F_{lab}"] = float(np.median([t[lab]["F"] for t in res["tests"].values()]))
    # same-tag affinity against its expectation over the user's unseen videos
    tag_levels, tagc = np.unique(vid.g_tag.to_numpy(), return_inverse=True); nT = len(tag_levels)
    pre = ev[ev.src == "std_pre"]
    pu, pui = np.unique(pre.user_id.to_numpy(), return_inverse=True)
    A = np.zeros((len(pu), nT)); np.add.at(A, (pui, tagc[pre.video_id.to_numpy()]), 1)
    npre = A.sum(1); A = A / npre[:, None]
    pos = np.clip(np.searchsorted(pu, ucol), 0, len(pu) - 1)
    has = (pu[pos] == ucol) & (npre[pos] >= 20)
    aff_rows = np.where(has, A[pos, tagc[vcol]], 0.0)
    # expectation: sum over pool videos of the user's affinity to each video's tag, minus the seen ones
    pool_by_tag = np.bincount(tagc[in_pool], minlength=nT).astype(float)
    tot_u = A @ pool_by_tag
    expect = (np.where(has, tot_u[pos], 0.0) - cs(first * aff_rows)) / (npool - seen_n)
    m = rr & has
    # how much skipping seen videos should lower each draw's expected same-tag share
    shift = (expect - np.where(has, tot_u[pos], 0.0) / npool)[m]
    obs_raw = float(aff_rows[m].mean()); obs_adj = float((aff_rows[m] - shift).mean())
    pm, vm, dm = pos[m], vcol[m], ev.day.to_numpy()[m]
    order = np.argsort(dm, kind="stable"); starts = np.r_[0, np.flatnonzero(np.diff(dm[order])) + 1, len(dm)]
    rng = np.random.default_rng(L.SEED + 4); perm = []
    for _ in range(a.perm):
        vp = vm.copy()
        for s0, s1 in zip(starts[:-1], starts[1:]):
            ix = order[s0:s1]; vp[ix] = vm[ix][rng.permutation(len(ix))]
        perm.append(A[pm, tagc[vp]].mean())
    perm = np.array(perm)
    pv = lambda o: float((1 + (np.abs(perm - perm.mean()) >= abs(o - perm.mean())).sum()) / (1 + a.perm))
    res["affinity"] = {"n_draws": int(m.sum()), "permutation_mean": float(perm.mean()), "permutation_sd": float(perm.std()),
                       "observed_mean_same_tag_share": obs_raw, "z_raw": float((obs_raw - perm.mean()) / perm.std()), "p_raw": pv(obs_raw),
                       "expected_shift_from_skipping_seen_videos": float(shift.mean()),
                       "observed_minus_expected_shift": obs_adj, "z_adjusted": float((obs_adj - perm.mean()) / perm.std()), "p_adjusted": pv(obs_adj),
                       "share_of_departure_explained": float(shift.mean() / (obs_raw - perm.mean()))}
    res["explained_by_skipping_seen_videos"] = bool(res["min_p_bonferroni_minus_unseen_pool_mean"] > 0.05 and res["affinity"]["p_adjusted"] > 0.05)
    L.save_json(res, "a1b_unseen_pool.json", a.sample)
    for k, t in res["tests"].items():
        print(f"{k:28s} raw F {t['raw']['F']:.2f} p {t['raw']['p']:.4g} | adjusted F {t['minus_unseen_pool_mean']['F']:.2f} p {t['minus_unseen_pool_mean']['p']:.4g}")
    print({k: v for k, v in res.items() if k not in ("tests",)})


if __name__ == "__main__":
    main()
