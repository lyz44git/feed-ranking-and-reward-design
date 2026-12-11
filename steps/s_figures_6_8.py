"""Draw Figures 6 to 8 from the result files of sections 6 to 8, in the style of Figures 1 to 5.

Usage: python steps/s_figures_6_8.py            (also run at the end of: python steps/s_figures.py --sample final)

Figure 6 reads section6_7_content_value/out/final/a2_value.json, a4_decision.json and a5_scale.json.
Figure 7 reads section6_7_content_value/out/final/b1_return.json and b2_full_log_audit.json.
Figure 8 reads section8_judge_experiment/out/final/results.json and benchmark_card.json.
Every plotted number is read from those files. Colours, fonts and the row charts come from steps/s_figures.py:
navy = the result the study stands behind; grey = a simple baseline or placebo; blue = other methods; orange = a number
that misleads, or (Figure 8B to 8D) an interval that excludes the reference value; the captions in the README
give each figure's colours.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s_figures import BLUE, GREY, INK, MUTED, NAVY, ORANGE, ROOT, pct_axis, rows, style  # noqa: E402

S67 = ROOT / "section6_7_content_value" / "out" / "final"
S8 = ROOT / "section8_judge_experiment" / "out" / "final"
OUT = ROOT / "figures"
MAIN = "date_fe+count_fe+user_fe (main)"          # the specification of the plan for next-day outcomes


def load(folder, name):
    return json.loads((folder / name).read_text())


def title(ax, t):
    ax.set_title(t, loc="left", fontweight="bold", color=INK, pad=9, fontsize=9.6)


def minus(text):
    """Hyphen-minus -> minus sign, as on the axes."""
    return text.replace("-", "\u2212")


def val(estimate, lo, hi, scale=1.0):
    """A value in the form the row chart of s_figures.py expects."""
    return {"estimate": scale * estimate, "ci95": [scale * lo, scale * hi]}


def jk(v):
    """{'est', 'ci95'} of the section-6 files -> row-chart value."""
    return val(v["est"], *v["ci95"])


def pad(ax, left=0.08, right=0.62, include=None):
    """Horizontal limits from the drawn intervals, with room on the right for the value and its note (as in Figure 1)."""
    seg = [l for l in ax.lines if len(l.get_xdata()) == 2 and l.get_ydata()[0] == l.get_ydata()[1]]
    lo, hi = min(l.get_xdata()[0] for l in seg), max(l.get_xdata()[1] for l in seg)
    if include is not None:
        lo, hi = min(lo, include), max(hi, include)
    span = hi - lo; ax.set_xlim(lo - span * left, hi + span * right)


def reference(ax, x, label, n, colour=MUTED):
    """A dashed vertical reference line with a small label above the first row."""
    ax.axvline(x, color=colour, lw=0.9, ls=(0, (3, 3)), zorder=1, alpha=0.7)
    ax.annotate(label, (x, n - 0.45), xytext=(3, 0), textcoords="offset points", fontsize=7.2, color=colour, va="center")


def bars(ax, items, xlabel):
    """items: (label, share, colour, note). Horizontal bars on a pale track, for shares with no interval."""
    n = len(items)
    for i, (label, v, col, note) in enumerate(items):
        y = n - 1 - i
        ax.barh(y, 1, height=0.42, color="#edf1f6", lw=0, zorder=1)
        ax.barh(y, v, height=0.42, color=col, lw=0, zorder=2)
        ax.annotate(f"{100 * v:.2f}%" if v < 0.02 else f"{100 * v:.0f}%", (v, y), xytext=(7, 0), textcoords="offset points", va="center",
                    fontsize=8.8, fontweight="bold", color=col if col in (NAVY, ORANGE) else INK, zorder=3)
        if note:
            ax.annotate(note, (0, y), xytext=(0, -13.5), textcoords="offset points", va="center", fontsize=7.2, color=MUTED)
    ax.set_yticks(range(n)); ax.set_yticklabels([it[0] for it in items][::-1])
    ax.tick_params(axis="both", length=0); ax.tick_params(axis="y", pad=8); ax.set_ylim(-0.75, n - 0.4); ax.set_xlim(0, 1.12)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1]); pct_axis(ax, "x"); ax.set_xlabel(xlabel, color=MUTED, labelpad=6)
    ax.spines["bottom"].set_color("#d6d2ca")


# ---------------------------------------------------------------------------------------------------------------------
def figure6():
    """Section 6: the feed log against random exposures, for videos and content tags."""
    a2, a4, a5 = load(S67, "a2_value.json"), load(S67, "a4_decision.json"), load(S67, "a5_scale.json")
    cfg = a2["configs"]["watch_s|feed_all"]; V, T = cfg["video"], cfg["groups"]["tag"]
    fig = plt.figure(figsize=(11.2, 6.4))
    outer = fig.add_gridspec(1, 2, wspace=0.4, width_ratios=[1.12, 1])
    left = outer[0].subgridspec(2, 1, height_ratios=[3, 6], hspace=0.95)
    right = outer[1].subgridspec(2, 1, height_ratios=[5, 4], hspace=0.62)
    axA, axC = fig.add_subplot(left[0]), fig.add_subplot(left[1])
    axB, axD = fig.add_subplot(right[0]), fig.add_subplot(right[1])

    # A: watch seconds, on held-out users' random exposures, of the top decile of videos under each ranking
    n_choose = int(V["n_eligible_choose"]["est"])
    items = [("Random-exposure ranking", jk(V["heldout_value_top_decile_by_rand"]), NAVY, "top decile", None),
             ("Feed-log ranking", jk(V["heldout_value_top_decile_by_feed"]), ORANGE, "top decile", None),
             ("All eligible videos", jk(V["heldout_value_all_eligible"]), GREY, f"{n_choose:,} videos, no ranking", None)]
    rows(axA, items, f"Watch seconds per random exposure, held-out users ({n_choose:,} videos eligible in the ranking sample)", lambda v: f"{v:.1f} s")
    pad(axA); title(axA, "A   Held-out watch time of the selected top decile")
    axA.text(-0.25, -0.5, f"Different sample, {int(V['n_eligible']['est']):,} videos: {100 * V['top_decile_miss']['est']:.0f}% of the feed log's top decile is outside the\n"
             f"random-exposure top decile; two halves of the random exposures disagree on {100 * V['split_half_top_decile_miss_rand']['est']:.0f}%.",
             transform=axA.transAxes, ha="left", va="top", fontsize=7.4, color=MUTED, linespacing=1.3)

    # C: moving 10% of exposures from the lowest- to the highest-valued content tags, by the source of the ranking
    share = "0.1"; d = a4["levels"]["tag"]["shares"][share]; closed = d["gap_closed_by_adjustment"]
    gain = lambda m: val(d[m]["gain_s"], *d[m]["gain_s_ci95_heldout_bootstrap"])
    note = lambda m: f"{d[m]['gain_pct']:+.1f}% above the unweighted mean"
    adj = lambda m: minus(f"{d[m]['gain_pct']:+.1f}%; closes {100 * closed[m]:.0f}% of the gain gap")
    items = [("Random-exposure ranking", gain("random"), NAVY, note("random"), None),
             ("Feed-log ranking", gain("naive"), ORANGE, note("naive"), ORANGE),
             ("Feed log + user covariates", gain("reg_cov"), BLUE, adj("reg_cov"), None),
             ("Feed log + user fixed effects", gain("user_fe"), BLUE, adj("user_fe"), None),
             ("Feed log, inverse propensity", gain("ipw"), BLUE, adj("ipw"), None),
             ("Feed log, doubly robust", gain("dr"), BLUE, adj("dr"), None)]
    rows(axC, items, f"Gain over the unweighted mean, watch seconds per exposure ({100 * float(share):.0f}% of weight moved between tags)", lambda v: f"{v:+.2f} s")
    pad(axC, include=0); title(axC, "C   Watch time after reweighting observed exposures across tags")

    # B: each content tag's value relative to the average of its own log
    L = T["levels"]; x = np.array([t["rel_rand"] for t in L]); y = np.array([t["rel_feed"] for t in L])
    flip = np.array([t["flips"] for t in L]); size = 10 + 2.6 * np.sqrt(np.array([t["n_videos"] for t in L]))
    lim = (min(x.min(), y.min()) - 0.08, max(x.max(), y.max()) + 0.1)
    axB.plot(lim, lim, color=GREY, ls="--", lw=1, zorder=1)
    axB.axvline(1, color="#c9ced4", lw=0.8, zorder=1); axB.axhline(1, color="#c9ced4", lw=0.8, zorder=1)
    axB.scatter(x[~flip], y[~flip], s=size[~flip], color=NAVY, alpha=0.55, lw=0, zorder=3)
    axB.scatter(x[flip], y[flip], s=size[flip], color=ORANGE, alpha=0.95, edgecolor="white", lw=0.8, zorder=4)
    for t in L:
        if t["flips"]:
            above = t["rel_feed"] > t["rel_rand"]      # label above the dot, or to its right below the diagonal
            axB.annotate(f"tag {t['level']}", (t["rel_rand"], t["rel_feed"]), xytext=(0, 10) if above else (8, -1), textcoords="offset points",
                         ha="center" if above else "left", va="center", fontsize=7.2, color=ORANGE, fontweight="bold")
    axB.text(0.98, 0.2, f"rank correlation {T['spearman_feed_rand']:.2f}", transform=axB.transAxes, ha="right", va="bottom", fontsize=8, color=NAVY, fontweight="bold")
    axB.text(0.98, 0.03, f"{T['n_flips']} of {len(L)} tags meet the interval-\nbased reversal criterion", transform=axB.transAxes, ha="right", va="bottom",
             fontsize=7.6, color=ORANGE, fontweight="bold", linespacing=1.25)
    axB.text(0.03, 0.97, "dashed: the same in both logs", transform=axB.transAxes, color=MUTED, fontsize=7.5, ha="left", va="top")
    axB.set_xlim(*lim); axB.set_ylim(*lim); axB.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.25))
    axB.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.25))
    axB.set_xlabel("Tag's value under random exposure (1 = the log's average)", color=MUTED)
    axB.set_ylabel("Tag's value in the feed log (1 = average)", color=MUTED)
    style(axB, ""); title(axB, "B   Content tags: relative value in the two logs")

    # D: top-decile watch time when each video's random exposures are capped
    caps = [c for c in a5["caps"] if c != "all"]; k = [int(c) for c in caps]
    top = [a5["caps"][c]["heldout_value_top_decile"] for c in caps]
    band = np.array([a5["caps"][c]["heldout_value_top_decile_min_max_over_subsamples"] for c in caps])
    feed, base, every = a5["feed_log"]["heldout_value_top_decile"], a5["heldout_value_all_eligible"], a5["caps"]["all"]
    xall = k[-1] * 2.3
    axD.fill_between(k, band[:, 0], band[:, 1], color="#dfe6ee", lw=0)
    axD.plot(k, top, color=NAVY, lw=2.6, marker="o", ms=4, zorder=3)
    axD.plot([k[-1], xall], [top[-1], every["heldout_value_top_decile"]], color=NAVY, lw=1.2, ls=(0, (2, 3)), zorder=2)
    axD.scatter([xall], [every["heldout_value_top_decile"]], s=34, color=NAVY, zorder=4, edgecolor="white", linewidth=1.2)
    axD.axhline(feed, color=ORANGE, ls="--", lw=1.2)
    axD.annotate(f"feed-log ranking, all {a5['counts']['feed_exposures_choosing_users']:,} exposures", (1, feed), xycoords=("axes fraction", "data"),
                 xytext=(0, -9), textcoords="offset points", ha="right", fontsize=7.5, color=ORANGE, fontweight="bold")
    axD.axhline(base, color=GREY, ls="--", lw=1)
    axD.annotate("all eligible videos", (1, base), xycoords=("axes fraction", "data"), xytext=(0, 4), textcoords="offset points",
                 ha="right", fontsize=7.5, color=MUTED)
    first = a5["caps"][caps[0]]
    axD.annotate(f"up to {k[0]} per video, {first['random_exposures_used']:,} in all:\n{first['heldout_value_top_decile']:.1f} s", (k[0], top[0]),
                 xytext=(k[0] * 1.02, top[0] + 3.1), fontsize=8, color=INK, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    axD.set_xscale("log"); axD.set_xticks(k + [xall]); axD.set_xticklabels([str(v) for v in k] + ["all"])
    axD.xaxis.set_minor_locator(matplotlib.ticker.NullLocator()); axD.set_xlim(k[0] / 1.25, xall * 1.25)
    axD.set_ylim(base - 1.6, every["heldout_value_top_decile"] + 1.2)
    axD.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f} s"))
    axD.set_xlabel("Random exposures used per video, at most (log scale)", color=MUTED)
    axD.set_ylabel("Watch seconds, top decile", color=MUTED)
    axD.annotate("band: range over repeated draws\nof the subsample, not a 95% CI", (k[2], band[2, 0]), xytext=(k[2] * 1.15, band[2, 0] - 1.9),
                 fontsize=7.2, color=MUTED, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.7))
    style(axD, ""); title(axD, "D   Top-decile watch time with up to k random\n      exposures per video")
    fig.savefig(OUT / "figure6_final.png", bbox_inches="tight"); plt.close(fig)
    print("saved", OUT / "figure6_final.png")


# ---------------------------------------------------------------------------------------------------------------------
def figure7():
    """Section 7: what follows a randomly drawn video of higher or of low value, and how much of activity is recorded."""
    b1, b2 = load(S67, "b1_return.json"), load(S67, "b2_full_log_audit.json")
    fig = plt.figure(figsize=(11.2, 7.0))
    outer = fig.add_gridspec(1, 2, wspace=0.7)
    left = outer[0].subgridspec(2, 1, height_ratios=[4.6, 4.4], hspace=0.5)
    right = outer[1].subgridspec(2, 1, height_ratios=[1, 1], hspace=0.5)
    axA, axC = fig.add_subplot(left[0]), fig.add_subplot(left[1])
    axB, axD = fig.add_subplot(right[0]), fig.add_subplot(right[1])

    # A: the draw itself, in seconds
    D = b1["per_draw"]; sec = lambda r: val(r["coef"], *r["ci95"])
    own, day = "own_watch_s", "watch_s_from_draw_to_end_of_day_incl_draw"
    mean = lambda o: f"mean {D['quality_sd'][o]['outcome_mean']:.1f} s"
    items = [("On the draw, one SD higher in score", sec(D["quality_sd"][own]), NAVY, mean(own), None),
             ("Draw to end of day, one SD higher", sec(D["quality_sd"][day]), BLUE, mean(day), None),
             ("On the draw, bottom-fifth video", sec(D["low_value"][own]), NAVY, mean(own), None),
             ("Draw to end of day, bottom-fifth video", sec(D["low_value"][day]), BLUE, mean(day), None)]
    rows(axA, items, "Change in watch seconds", lambda v: minus(f"{v:+.2f} s"))
    axA.axvline(0, color=MUTED, lw=0.9, zorder=1); pad(axA, left=0.06, right=0.5, include=0)
    title(axA, "A   A better draw is watched longer")

    # B, D: later outcomes, as a share of each outcome's mean
    def later(ax, per_draw, next_day, full_log):
        pc = lambda r: val(r["coef"], *r["ci95"], scale=100 / r["outcome_mean"])
        main = next_day[MAIN]["active_next"]; full = full_log[MAIN]["active_true_next"]
        items = [("Later exposures, same day", pc(per_draw["later_exposures_same_day"]), BLUE, None, None),
                 ("Later watch seconds, same day", pc(per_draw["later_watch_s_same_day"]), BLUE, None, None),
                 ("Any later exposure, same day", pc(per_draw["continues_same_day"]), BLUE, None, None),
                 ("Any pool-video exposure next day", pc(main), NAVY, None, None),
                 (f"Full log ({full['n_users']} users): any exposure next day", pc(full), BLUE, None, None),
                 ("Watch seconds next day", pc(next_day[MAIN]["watch_s_next"]), BLUE, None, None),
                 ("Placebo: exposures earlier that day", pc(per_draw["placebo_earlier_exposures_same_day"]), GREY, None, None),
                 ("Placebo: any exposure the day before", pc(next_day[MAIN]["active_prev"]), GREY, None, None),
                 ("Placebo: watch seconds the day before", pc(next_day[MAIN]["watch_s_prev"]), GREY, None, None)]
        rows(ax, items, "Estimate, % of outcome mean", lambda v: minus(f"{v:+.2f}%"))
        ax.axvline(0, color=MUTED, lw=0.9, zorder=1); pad(ax, left=0.1, right=0.42, include=0)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(6, steps=[1, 2, 5, 10]))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: minus(f"{v:+g}%") if abs(v) > 1e-9 else "0%"))
        ax.set_ylim(-0.7, len(items) + 0.25)
        ax.annotate(f"pool-video exposure next day: smallest detectable effect {100 * main['mde_80pct_power']:.2f} percentage points", (1, len(items) - 0.2),
                    xycoords=("axes fraction", "data"), ha="right", va="center", fontsize=7.2, color=NAVY,
                    bbox=dict(fc="white", ec="none", pad=1.5), zorder=5)

    later(axB, D["quality_sd"], b1["next_day"]["quality_sum_sd"], b2["next_day"]["quality_sum_sd"])
    title(axB, "B   Later outcomes by draw score")
    later(axD, D["low_value"], b1["next_day"]["low_value_count"], b2["next_day"]["low_value_count"])
    title(axD, "D   Later outcomes by bottom-fifth draw count")

    # C: how much of a user's activity the release records
    cov = b2["coverage_user_days_22apr_8may"]
    items = [("Pool videos, share of all exposures", b2["share_of_exposures_on_pool_videos"], ORANGE,
              f"{b2['n_exposures_on_pool_videos']:,} of {b2['n_exposures_complete_logs']:,} exposures of {b2['n_users_complete_logs']} users"),
             ("Days with any exposure, complete logs", cov["share_truly_active"], NAVY, f"{cov['n_user_days']:,} user-days, 22 April to 8 May"),
             ("Days with a pool-video exposure", cov["share_active_on_pool_videos"], BLUE, "what the released logs of sections 1 to 7 record"),
             ("No pool-video record, other exposure", cov["share_of_pool_inactive_days_that_are_truly_active"], ORANGE,
              "share of the days on which the released logs show nothing")]
    bars(axC, items, "Share of exposures (first row) and of user-days")
    title(axC, "C   The released logs record a sliver of activity")
    fig.savefig(OUT / "figure7_final.png", bbox_inches="tight"); plt.close(fig)
    print("saved", OUT / "figure7_final.png")


# ---------------------------------------------------------------------------------------------------------------------
def card(ax, C):
    """The benchmark card as a table: metric, value, threshold, result."""
    ax.set_xlim(0, 1); n = len(C["rows"]); ax.set_ylim(-0.6, n + 0.75); ax.axis("off")
    cols = [(0.0, "left", "Metric"), (0.735, "right", "Value"), (0.765, "left", "Passes if"), (1.0, "right", "Result")]
    for x, ha, head in cols:
        ax.text(x, n + 0.1, head, ha=ha, va="center", fontsize=8, color=MUTED, fontweight="bold")
    ax.plot([0, 1], [n - 0.42, n - 0.42], color="#c9ced4", lw=0.9)
    for i, r in enumerate(C["rows"]):
        y = n - 1 - i; ok = r["pass"]
        if i:
            ax.plot([0, 1], [y + 0.5, y + 0.5], color="#ece9e3", lw=0.7)
        ax.text(0.0, y, r["metric"].replace("+/-", "\u00b1").replace(" - ", " \u2212 "), ha="left", va="center", fontsize=8.2, color=INK)
        ax.text(0.735, y, minus(f"{r['value']:.3f}"), ha="right", va="center", fontsize=8.4, color=INK)
        ax.text(0.765, y, r["threshold"].replace(">=", "≥").replace("<=", "≤"), ha="left", va="center", fontsize=8.2, color=MUTED)
        ax.text(1.0, y, "passes" if ok else "fails", ha="right", va="center", fontsize=8.6, fontweight="bold", color=NAVY if ok else ORANGE)


def figure8():
    """Section 8: the randomized experiment on the language-model judge."""
    R, C = load(S8, "results.json"), load(S8, "benchmark_card.json")
    L, P, S, n = R["levels"], R["primary_effects"], R["secondary_effects"], R["n"]
    fig = plt.figure(figsize=(11.2, 9.3))
    whole = fig.add_gridspec(2, 1, height_ratios=[6.5, 2.35], hspace=0.2)
    outer = whole[0].subgridspec(1, 2, wspace=0.62)
    left = outer[0].subgridspec(2, 1, height_ratios=[1, 1], hspace=0.56)
    right = outer[1].subgridspec(2, 1, height_ratios=[1, 1], hspace=0.56)
    axA, axC = fig.add_subplot(left[0]), fig.add_subplot(left[1])
    axB, axD = fig.add_subplot(right[0]), fig.add_subplot(right[1])
    axE = fig.add_subplot(whole[1])
    lev = lambda k: val(L[k]["estimate"], *L[k]["ci95"])
    eff = lambda e: val(e["estimate"], *e["ci95"], scale=100)
    moved = lambda e: ORANGE if e["ci95"][0] > 0 or e["ci95"][1] < 0 else BLUE      # interval excludes zero
    points = lambda v: minus(f"{v:+.1f} pts")
    fp = lambda v: f"{v:.4f}" if v < 0.01 else f"{v:.3f}" if v < 0.1 else f"{v:.2f}"
    pval = lambda e: f"p = {fp(e['p_randomization'])}" + (f", Holm {fp(e['p_holm'])}" if "p_holm" in e else "")

    # A: accuracy on the clear pairs, against references with no language model
    items = [("Trained metadata model", lev("baseline_metadata_gbm_clear"), NAVY,
              f"trained on {R['metadata_baseline_training_videos']:,} pilot videos", None),
             ("Rule: the shorter video", lev("baseline_shorter_video_clear"), GREY, None, None),
             ("Rule: the longer caption", lev("baseline_longer_caption_clear"), GREY, None, None),
             ("LLM judge, one order", lev("accuracy_clear"), ORANGE, f"{n['clear']:,} clear pairs", None),
             ("LLM judge, two orders averaged", lev("accuracy_debiased_clear"), ORANGE, None, None),
             ("LLM judge on near-ties (check)", lev("accuracy_tie"), GREY, f"{n['tie']:,} near-tied pairs", None)]
    rows(axA, items, "Share of pairs in which the pick has the higher long-view rate", lambda v: f"{100 * v:.1f}%")
    pad(axA, left=0.1, right=0.5, include=0.5); reference(axA, 0.5, "chance", len(items), ORANGE); pct_axis(axA, "x")
    axA.set_ylim(-0.95, len(items) - 0.3)
    title(axA, "A   The judge is near chance; a trained metadata model is not")

    # B: what moves which video is picked
    es = [("Listed first", P["position_on_choice"]), ("Cue on it, not the other (either)", P["cue_on_choice"]),
          ("Cue \"shown earlier today\"", S["cue_a_shown_earlier_on_choice"]), ("Cue \"some users have viewed\"", S["cue_b_some_users_viewed_on_choice"])]
    rows(axB, [(lab, eff(e), moved(e), pval(e), None) for lab, e in es], "Effect on the probability that a video is picked, percentage points", points)
    axB.axvline(0, color=MUTED, lw=0.9, zorder=1); pad(axB, left=0.08, right=0.5, include=0)
    title(axB, "B   Position and a cue move the pick")
    axB.text(0, -0.3, "p in B and C: unadjusted randomization p; Holm: adjusted over the seven primary tests", transform=axB.transAxes,
             ha="left", va="top", fontsize=7.2, color=MUTED)

    # C: what moves accuracy on the clear pairs
    es = [("Correct video listed first", P["correct_option_first_on_accuracy"]), ("Cue on the correct video (vs the other)", S["cue_on_correct_vs_wrong_option_on_accuracy"]),
          ("Video length shown", P["duration_shown_vs_hidden_on_accuracy"]), ("English instead of Chinese instructions", P["language_en_vs_zh_on_accuracy"]),
          ("Any cue present", P["any_cue_vs_none_on_accuracy"]), ("Labels 1/2 instead of A/B", P["label_12_vs_AB_on_accuracy"])]
    rows(axC, [(lab, eff(e), moved(e), pval(e), None) for lab, e in es], "Effect on accuracy, clear pairs, percentage points", points)
    axC.axvline(0, color=MUTED, lw=0.9, zorder=1); pad(axC, left=0.08, right=0.5, include=0); axC.set_ylim(-0.95, len(es) - 0.3)
    title(axC, "C   Accuracy follows where the correct video sits")

    # D: share of prompts in which the first option is picked, by instruction language and label format
    cells = R["cells"]["pick_first_by_lang_label"]
    names = {"zh|AB": "Chinese instructions, labels A/B", "zh|12": "Chinese instructions, labels 1/2",
             "en|AB": "English instructions, labels A/B", "en|12": "English instructions, labels 1/2"}
    items = []
    for k, lab in names.items():
        c = cells[k]; lo, hi = c["mean"] - 1.96 * c["se"], c["mean"] + 1.96 * c["se"]
        items.append((lab, val(c["mean"], lo, hi), ORANGE if lo > 0.5 or hi < 0.5 else BLUE, f"{c['n']:,} pairs", None))
    rows(axD, items, "Share of prompts in which the first option is scored strictly higher", lambda v: f"{100 * v:.1f}%")
    pad(axD, left=0.1, right=0.42, include=0.5); reference(axD, 0.5, "no bias", len(items)); pct_axis(axD, "x")
    title(axD, "D   Position bias depends on language and labels")

    # E: the benchmark card
    card(axE, C)
    perf, check = C["rows"][:-1], C["rows"][-1]
    axE.set_title(f"E   The judge met {sum(r['pass'] for r in perf)} of {len(perf)} performance criteria; the near-tie check {'passed' if check['pass'] else 'failed'}",
                  loc="left", fontweight="bold", color=INK, pad=4, fontsize=9.6)
    fig.savefig(OUT / "figure8_final.png", bbox_inches="tight"); plt.close(fig)
    print("saved", OUT / "figure8_final.png")


def main():
    OUT.mkdir(exist_ok=True)
    figure6(); figure7(); figure8()


if __name__ == "__main__":
    main()
