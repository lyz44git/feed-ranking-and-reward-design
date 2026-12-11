"""Study B, step 2 (addendum). Audit of the Pure release's coverage against complete logs, and Study B on true activity.

Run:  python steps/b2_full_log_audit.py --sample pilot|final      (after b1_return.py)
KuaiRand-Pure keeps only exposures to the 7,583 pool videos. KuaiRand-1K holds the COMPLETE logs (all videos) of
users 0-999 of the same release, with the same user and video ids. For those users this step
  (i)  measures how well "activity on pool videos" tracks true activity, and
  (ii) re-estimates the Study B reduced-form effects with outcomes from the complete logs.
The archive must be extracted to cache/kuairand_1k/ (see README). Writes out/<sample>/b2_full_log_audit.json.
"""
import argparse
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import cvlib as L
from b1_return import D0, D1, center_by, nbin, reg, winsor

K1 = L.CACHE / "kuairand_1k" / "KuaiRand-1K" / "data"
FILES = ("log_random_4_22_to_5_08_1k.csv", "log_standard_4_08_to_4_21_1k.csv", "log_standard_4_22_to_5_08_1k.csv")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--sample", required=True)
    a = ap.parse_args()
    L.guard(a.sample)
    w = "user_id % 5 = 0" if a.sample == "pilot" else "user_id % 5 <> 0"
    c = duckdb.connect()
    union = " union all ".join(f"select user_id, video_id, date, time_ms, play_time_ms, is_rand, tab from read_csv_auto('{K1 / f}') where {w}" for f in FILES)
    full = c.sql(f"""select *, date_diff('day', date '2022-04-08', strptime(cast(date as varchar), '%Y%m%d')::date) as day,
                            play_time_ms / 1000.0 as play from ({union}) order by user_id, time_ms, video_id""").df()
    nV_pool = 7583
    full["pool"] = full.video_id < nV_pool
    users_1k = np.unique(full.user_id.to_numpy())
    dr = pd.read_parquet(L.CACHE / f"{a.sample}_b_draws.parquet"); dr = dr[dr.user_id.isin(users_1k)].reset_index(drop=True)
    ud = pd.read_parquet(L.CACHE / f"{a.sample}_b_userdays.parquet"); ud = ud[ud.user_id.isin(users_1k)].reset_index(drop=True)
    res = {"sample": a.sample, "n_users_complete_logs": int(len(users_1k)), "n_exposures_complete_logs": int(len(full)),
           "n_exposures_on_pool_videos": int(full.pool.sum()), "share_of_exposures_on_pool_videos": float(full.pool.mean()),
           "share_of_watch_seconds_on_pool_videos": float(full.play[full.pool].sum() / full.play.sum()),
           "n_user_days_with_draw": int(len(ud)), "n_draws": int(len(dr))}

    # ---------- (i) coverage audit on the user x day grid, 22 Apr - 8 May
    day_true = full.groupby(["user_id", "day"]).agg(exp=("video_id", "size"), watch=("play", "sum")).reset_index()
    day_pool = full[full.pool].groupby(["user_id", "day"]).agg(exp_pool=("video_id", "size"), watch_pool=("play", "sum")).reset_index()
    grid = pd.MultiIndex.from_product([users_1k, np.arange(D0, D1 + 2)], names=["user_id", "day"]).to_frame(index=False)
    grid = grid.merge(day_true, how="left").merge(day_pool, how="left").fillna(0.0)
    t, p = grid.exp > 0, grid.exp_pool > 0
    res["coverage_user_days_22apr_8may"] = {
        "n_user_days": int(len(grid)), "share_truly_active": float(t.mean()), "share_active_on_pool_videos": float(p.mean()),
        "share_of_pool_inactive_days_that_are_truly_active": float(t[~p].mean()), "share_of_truly_active_days_seen_in_pool": float(p[t].mean()),
        "share_of_truly_inactive_days_flagged_inactive": float((~p[~t]).mean()) if (~t).any() else None,
        "corr_active_indicator": float(np.corrcoef(t, p)[0, 1]),
        "corr_log1p_exposures": float(np.corrcoef(np.log1p(grid.exp), np.log1p(grid.exp_pool))[0, 1]),
        "corr_log1p_watch_s": float(np.corrcoef(np.log1p(grid.watch), np.log1p(grid.watch_pool))[0, 1]),
        "mean_true_exposures_per_active_day": float(grid.exp[t].mean()), "mean_pool_exposures_per_active_day": float(grid.exp_pool[t].mean())}
    two_way = lambda x: L.demean_fe(x, [grid.user_id.to_numpy(), grid.day.to_numpy()])[:, 0]
    res["coverage_user_days_22apr_8may"]["corr_log1p_exposures_within_user_and_date"] = float(
        np.corrcoef(two_way(np.log1p(grid.exp.to_numpy())), two_way(np.log1p(grid.exp_pool.to_numpy())))[0, 1])

    # ---------- (ii) user-day reduced form with outcomes from the complete logs
    for lag, nm in ((1, "next"), (-1, "prev")):
        for src, tab in (("true", day_true.rename(columns={"exp": "e", "watch": "w"})), ("pool", day_pool.rename(columns={"exp_pool": "e", "watch_pool": "w"}))):
            tt = tab.copy(); tt["day"] = tt.day - lag
            ud = ud.merge(tt.rename(columns={"e": f"exp_{src}_{nm}", "w": f"watch_{src}_{nm}"}), on=["user_id", "day"], how="left")
    ud = ud.fillna(0.0)
    cl, day, N = ud.user_id.to_numpy(), ud.day.to_numpy() * 10 + ud.fold.to_numpy(), ud.N.to_numpy()
    Y = {}
    for src in ("true", "pool"):
        for nm in ("next", "prev"):
            e, wv = ud[f"exp_{src}_{nm}"].to_numpy(), ud[f"watch_{src}_{nm}"].to_numpy()
            Y[f"active_{src}_{nm}"] = (e > 0).astype(float); Y[f"log1p_exposures_{src}_{nm}"] = np.log1p(e)
            Y[f"log1p_watch_s_{src}_{nm}"] = np.log1p(wv); Y[f"watch_s_{src}_{nm}"] = winsor(wv)
    res["user_day"] = {"share_truly_active_next_day": float(Y["active_true_next"].mean()), "share_pool_active_next_day": float(Y["active_pool_next"].mean()),
                       "share_truly_active_next_day_given_pool_inactive": float(Y["active_true_next"][Y["active_pool_next"] == 0].mean())}
    specs = {"date_fe+count_fe+user_fe (main)": [day, nbin(N), cl], "date_fe+count_fe": [day, nbin(N)]}
    res["next_day"] = {}
    for tn, T in (("quality_sum_sd", ud.S.to_numpy()), ("low_value_count", ud.Lc.to_numpy())):
        res["next_day"][tn] = {}
        for sn, fes in specs.items():
            out = {}
            for o, yv in Y.items():
                out[o] = reg(yv, T, fes, cl) if yv.std() > 0 else {"note": "outcome has no variation"}
            res["next_day"][tn][sn] = out

    # ---------- per draw, same day, from the complete logs (all videos)
    full = L.add_within_day(full)
    key = ["user_id", "time_ms", "video_id"]
    m = dr.merge(full[full.is_rand == 1][key + ["after_n", "after_w", "before_n", "next_gap_ms"]].drop_duplicates(key), on=key, how="left")
    res["per_draw_matched_share"] = float(m.after_n.notna().mean())
    m = m[m.after_n.notna()].reset_index(drop=True)
    fe = m.day.to_numpy() * 10 + m.fold.to_numpy(); cu = m.user_id.to_numpy()
    gap = m.next_gap_ms.to_numpy()
    per_out = {"own_watch_s": m.play.to_numpy(),
               "later_exposures_same_day_all_videos": winsor(m.after_n.to_numpy().astype(float)),
               "later_watch_s_same_day_all_videos": winsor(m.after_w.to_numpy()),
               "watch_s_from_draw_to_end_of_day_incl_draw": winsor((m.play + m.after_w).to_numpy()),
               "continues_same_day": (m.after_n > 0).to_numpy().astype(float),
               "next_exposure_within_5min": (gap <= 5 * 60 * 1000).astype(float),
               "next_exposure_within_30min": (gap <= 30 * 60 * 1000).astype(float),
               "placebo_earlier_exposures_same_day_all_videos": winsor(m.before_n.to_numpy().astype(float))}
    res["per_draw"] = {"n_draws": int(len(m)), "n_users": int(m.user_id.nunique()),
                       "quality_sd": {o: reg(yv, m.zc.to_numpy(), [fe], cu) for o, yv in per_out.items()},
                       "low_value": {o: reg(yv, m.lowc.to_numpy(), [fe], cu) for o, yv in per_out.items()}}
    L.save_json(res, "b2_full_log_audit.json", a.sample)
    show = lambda r: f"{r['coef']:+.5f} (se {r['se']:.5f}, t {r['t']:+.2f}, mean {r['outcome_mean']:.3f}, mde% {r['mde_pct_of_mean']:.2f})"
    print({k: v for k, v in res.items() if not isinstance(v, dict)}); print(res["coverage_user_days_22apr_8may"]); print(res["user_day"])
    for tn in res["next_day"]:
        for o, r in res["next_day"][tn]["date_fe+count_fe+user_fe (main)"].items():
            print(tn, f"{o:32s}", show(r) if "coef" in r else r)
    for tn in ("quality_sd", "low_value"):
        for o, r in res["per_draw"][tn].items():
            print("per-draw", tn, f"{o:46s}", show(r))


if __name__ == "__main__":
    main()
