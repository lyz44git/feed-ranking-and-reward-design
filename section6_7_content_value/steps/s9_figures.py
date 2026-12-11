"""Figures from the JSON results.  Run:  python steps/s9_figures.py --sample final   (after all other steps)"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import cvlib as L

NAVY, GREY, BLUE, ORANGE = "#1f3b63", "#9a9a9a", "#5b8fd1", "#e07b39"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
LABEL = {"naive": "Feed log", "reg_cov": "Feed log + user covariates", "user_fe": "Feed log + user fixed effects", "ipw": "Feed log, inverse-propensity",
         "dr": "Feed log, doubly robust", "naive_eqv": "Feed log, equal weight per video", "dr_eqv": "Doubly robust, equal weight per video",
         "random": "Random exposures"}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--sample", default="final")
    s = ap.parse_args().sample
    J = lambda n: json.loads((L.OUT / s / n).read_text())
    a1, a2, a3, a4, a5, b1 = (J(f"{n}.json") for n in ("a1_randomization", "a2_value", "a3_adjust", "a4_decision", "a5_scale", "b1_return"))
    fig_dir = L.OUT / "fig" if s == "final" else L.OUT / s / "fig"; fig_dir.mkdir(parents=True, exist_ok=True)
    cfg = a2["configs"]["watch_s|feed_all"]

    # ---- Figure 1: feed-log value against randomized value
    vals = pd.read_parquet(L.CACHE / f"{s}_video_values.parquet")
    e = vals.watch_s_n_feed_all >= a2["eligibility_min_feed_exposures"]
    x, y = vals.watch_s_rand_all_eb[e].to_numpy(), vals.watch_s_feed_all_eb[e].to_numpy()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
    topf = y >= np.quantile(y, 0.9); topr = x >= np.quantile(x, 0.9)
    ax[0].scatter(x[~topf], y[~topf], s=4, c=GREY, alpha=0.35, lw=0, label="other videos")
    ax[0].scatter(x[topf & ~topr], y[topf & ~topr], s=7, c=ORANGE, alpha=0.8, lw=0, label="feed-log top 10%, not top 10% at random")
    ax[0].scatter(x[topf & topr], y[topf & topr], s=7, c=NAVY, alpha=0.9, lw=0, label="top 10% in both")
    ax[0].axvline(np.quantile(x, 0.9), c="k", lw=0.5, ls=":")
    ax[0].set_xlabel("Watch seconds per random exposure (shrunk)"); ax[0].set_ylabel("Watch seconds per standard-feed exposure (shrunk)")
    v = cfg["video"]
    ax[0].set_title(f"A. Videos (n = {int(e.sum()):,}): rank correlation {v['spearman_feed_rand']['est']:.2f};\n"
                    f"{100 * v['top_decile_miss']['est']:.0f}% of the feed-log top decile is not top decile at random", loc="left", fontsize=9)
    ax[0].legend(frameon=False, fontsize=7.5, loc="upper right")
    g = pd.DataFrame(cfg["groups"]["tag"]["levels"]).sort_values("rel_rand")
    yy = np.arange(len(g))
    for i, r in enumerate(g.itertuples()):
        col = ORANGE if r.flips else (GREY if not (r.overstated or r.understated) else BLUE)
        ax[1].plot([r.rel_rand, r.rel_feed], [i, i], c=col, lw=1.2)
    ax[1].scatter(g.rel_rand, yy, c=NAVY, s=16, zorder=3, label="random exposure")
    ax[1].scatter(g.rel_feed, yy, facecolors="white", edgecolors=NAVY, s=16, zorder=3, label="feed log")
    ax[1].axvline(1, c="k", lw=0.5, ls=":"); ax[1].set_yticks(yy); ax[1].set_yticklabels(g.level, fontsize=6)
    ax[1].set_xlabel("Value relative to the log's overall mean (1 = average)"); ax[1].set_ylabel("Tag id (anonymised; first tag of the video)")
    ax[1].set_title(f"B. Tags: rank correlation {cfg['groups']['tag']['spearman_feed_rand']:.2f}; "
                    f"{cfg['groups']['tag']['n_flips']} flip side of the average (orange)", loc="left", fontsize=9)
    ax[1].legend(frameon=False, fontsize=7.5, loc="lower right")
    fig.tight_layout(); fig.savefig(fig_dir / "fig1_feed_vs_random_value.png"); plt.close(fig)

    # ---- Figure 2: reallocation gain by ranking source
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for k, lev in enumerate(("tag", "video")):
        d = a4["levels"][lev]["shares"]["0.1"]; base = a4["levels"][lev]["baseline_watch_s"]
        ms = [m for m in ("naive", "reg_cov", "user_fe", "ipw", "dr", "naive_eqv", "dr_eqv", "random") if m in d]
        est = np.array([d[m]["gain_s"] for m in ms]); ci = np.array([d[m]["gain_s_ci95_heldout_bootstrap"] for m in ms])
        cols = [GREY if m == "naive" else NAVY if m == "random" else BLUE for m in ms]
        yy = np.arange(len(ms))[::-1]
        ax[k].barh(yy, est, color=cols, height=0.6)
        ax[k].errorbar(est, yy, xerr=[est - ci[:, 0], ci[:, 1] - est], fmt="none", ecolor="k", lw=0.8, capsize=2)
        ax[k].set_yticks(yy); ax[k].set_yticklabels([LABEL[m] for m in ms], fontsize=8); ax[k].axvline(0, c="k", lw=0.5)
        ax[k].set_xlabel(f"Gain in watch seconds per exposure (baseline {base:.2f} s)")
        ax[k].set_title(f"{'A' if k == 0 else 'B'}. Move 10% of exposures from bottom to top {lev}s; ranking from:", loc="left", fontsize=9)
    fig.tight_layout(); fig.savefig(fig_dir / "fig2_reallocation_gain.png"); plt.close(fig)

    # ---- Figure 3: randomization check and scale
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    t_r, t_s = a1["logs"]["random"]["tests"], a1["logs"]["standard_same_dates"]["tests"]
    names = list(t_r); yy = np.arange(len(names))[::-1]
    ax[0].barh(yy + 0.2, [t_s[n]["F"] for n in names], height=0.38, color=ORANGE, label="standard feed")
    ax[0].barh(yy - 0.2, [t_r[n]["F"] for n in names], height=0.38, color=NAVY, label="random exposures")
    ax[0].axvline(1, c="k", lw=0.5, ls=":"); ax[0].set_xscale("log"); ax[0].set_yticks(yy); ax[0].set_yticklabels(names, fontsize=7.5)
    ax[0].set_xlabel("F statistic of 33 user covariates for each trait of the exposed video (1 = no relation)")
    ax[0].set_title("A. Do user covariates predict the exposed video? Barely at random, strongly in the feed", loc="left", fontsize=9); ax[0].legend(frameon=False, fontsize=8)
    caps = [c for c in a5["caps"] if c != "all"]
    xs = [int(c) for c in caps]; tops = [a5["caps"][c]["heldout_value_top_decile"] for c in caps]
    ax[1].plot(xs, tops, "o-", c=NAVY, label="ranked by random exposures, at most k per video")
    ax[1].axhline(a5["feed_log"]["heldout_value_top_decile"], c=ORANGE, ls="--", label="ranked by the feed log (all of it)")
    ax[1].axhline(a5["heldout_value_all_eligible"], c=GREY, ls=":", label="all eligible videos")
    ax[1].set_xscale("log"); ax[1].set_xticks(xs); ax[1].set_xticklabels(xs)
    ax[1].set_xlabel("Random exposures kept per video (k)"); ax[1].set_ylabel("Held-out watch seconds of the chosen top 10%")
    ax[1].set_title("B. How many random exposures per video beat the feed log", loc="left", fontsize=9); ax[1].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(fig_dir / "fig3_randomization_and_scale.png"); plt.close(fig)

    # ---- Figure 4: Study B
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    rows = [("per_draw", "own_watch_s", "Watch seconds on the draw itself"), ("per_draw", "later_exposures_same_day", "Later pool-video exposures, same day"),
            ("per_draw", "later_watch_s_same_day", "Later pool-video watch seconds, same day"), ("per_draw", "continues_same_day", "Any later pool-video exposure, same day"),
            ("next", "active_next", "Any pool-video exposure next day"), ("next", "log1p_exposures_next", "Pool-video exposures next day (log)"),
            ("next", "watch_s_next", "Pool-video watch seconds next day"),
            ("per_draw", "placebo_earlier_exposures_same_day", "Placebo: exposures earlier that day"), ("next", "active_prev", "Placebo: any pool-video exposure the day before"), ("next", "watch_s_prev", "Placebo: pool-video watch seconds the day before")]
    for k, (tp, tn, title) in enumerate((("quality_sd", "quality_sum_sd", "A. A draw one SD higher in value"), ("low_value", "low_value_count", "B. One more low-value draw (bottom fifth)"))):
        yy = np.arange(len(rows))[::-1]
        for i, (kind, o, lab) in enumerate(rows):
            r = b1["per_draw"][tp][o] if kind == "per_draw" else b1["next_day"][tn]["date_fe+count_fe+user_fe (main)"][o]
            m = r["outcome_mean"]; est, lo, hi = 100 * r["coef"] / m, 100 * r["ci95"][0] / m, 100 * r["ci95"][1] / m
            col = GREY if "placebo" in o or o.endswith("prev") else NAVY
            if abs(est) > 6:
                ax[k].annotate(f"{est:+.0f}% ({lo:+.0f} to {hi:+.0f})", (0, yy[i]), fontsize=7.5, color=col, va="center", ha="center", bbox=dict(fc="white", ec="none", pad=1))
            else:
                ax[k].errorbar(est, yy[i], xerr=[[est - lo], [hi - est]], fmt="o", c=col, ms=4, lw=1, capsize=2)
        ax[k].axvline(0, c="k", lw=0.5); ax[k].set_yticks(yy); ax[k].set_yticklabels([r[2] for r in rows], fontsize=8)
        ax[k].set_xlim(-6, 6); ax[k].set_xlabel("Effect, % of the outcome's mean (95% interval, clustered by user)"); ax[k].set_title(title, loc="left", fontsize=9)
    fig.tight_layout(); fig.savefig(fig_dir / "fig4_same_day_and_next_day.png"); plt.close(fig)
    print("figures in", fig_dir)


if __name__ == "__main__":
    main()
