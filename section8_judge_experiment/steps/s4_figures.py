"""Figures, drawn only from out/final/results.json and benchmark_card.json. Usage: python steps/s4_figures.py"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
R = json.loads((ROOT / "out/final/results.json").read_text()); C = json.loads((ROOT / "out/final/benchmark_card.json").read_text())
FIG = ROOT / "out/fig"; FIG.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, INK, GREY, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GREY, "axes.labelcolor": INK, "xtick.color": GREY, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 160, "savefig.bbox": "tight",
                     "font.family": "DejaVu Sans"})
L = R["levels"]; n = R["n"]


def forest(ax, rows, ref, xlabel, color=BLUE):
    """rows: (label, estimate, lo, hi). Horizontal dot-and-interval chart with a reference line."""
    for i, (lab, e, lo, hi) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot([lo, hi], [y, y], color=color, lw=2, solid_capstyle="round"); ax.plot(e, y, "o", color=color, ms=7, mec="white", mew=1.5)
        ax.annotate(f"{e:+.3f}" if ref == 0 else f"{e:.3f}", (hi, y), xytext=(6, 0), textcoords="offset points", va="center", color=INK, fontsize=9)
    ax.axvline(ref, color=GREY, lw=1, ls="--"); ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1])
    ax.set_ylim(-0.6, len(rows) - 0.4); ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True); ax.set_xlabel(xlabel)
    ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)


def lv(k):
    z = L[k]; return z["estimate"], z["ci95"][0], z["ci95"][1]


# Figure 1: accuracy against the randomized benchmark, with reference points
fig, ax = plt.subplots(figsize=(7.6, 3.6))
rows = [("LLM judge, one order", *lv("accuracy_clear")), ("LLM judge, two orders averaged", *lv("accuracy_debiased_clear")),
        ("Longer caption", *lv("baseline_longer_caption_clear")), ("Shorter video", *lv("baseline_shorter_video_clear")),
        ("Metadata model (LightGBM, no text)", *lv("baseline_metadata_gbm_clear")), ("LLM judge on near-ties (check)", *lv("accuracy_tie"))]
forest(ax, rows, 0.5, "Share of pairs where the pick has the higher long-view rate\n(95% interval; dashed line = coin flip)")
for i in (2, 3, 4):
    y = len(rows) - 1 - i; ax.lines[2 * i].set_color(ORANGE); ax.lines[2 * i + 1].set_color(ORANGE)
ax.set_title(f"The judge is two points above a coin flip; a metadata model is 28 above\n{n['clear']:,} clear pairs, {n['tie']:,} near-ties", loc="left", fontsize=11, color=INK)
ax.plot([], [], "o-", color=BLUE, label="language-model judge"); ax.plot([], [], "o-", color=ORANGE, label="no language model")
ax.legend(frameon=False, loc="lower right", fontsize=9)
fig.savefig(FIG / "fig1_accuracy.png"); plt.close(fig)

# Figure 2: randomized main effects
P, S = R["primary_effects"], R["secondary_effects"]
e = lambda d, k: (d[k]["estimate"], d[k]["ci95"][0], d[k]["ci95"][1])
fig, axs = plt.subplots(1, 2, figsize=(13.5, 3.8), gridspec_kw={"wspace": 1.0})
forest(axs[0], [("Shown first (position)", *e(P, "position_on_choice")), ("Carries a cue (either sentence)", *e(P, "cue_on_choice")),
                ("  cue: 'shown earlier today'", *e(S, "cue_a_shown_earlier_on_choice")),
                ("  cue: 'some users have viewed'", *e(S, "cue_b_some_users_viewed_on_choice"))], 0,
       "Effect on the probability that a video is picked")
axs[0].set_title("A. What moves the judge's choice", loc="left", fontsize=11)
forest(axs[1], [("Correct option shown first", *e(P, "correct_option_first_on_accuracy")), ("Labels 1/2 instead of A/B", *e(P, "label_12_vs_AB_on_accuracy")),
                ("English instead of Chinese instructions", *e(P, "language_en_vs_zh_on_accuracy")),
                ("Video length shown", *e(P, "duration_shown_vs_hidden_on_accuracy")), ("Any cue present", *e(P, "any_cue_vs_none_on_accuracy")),
                ("Cue on the correct option (vs wrong)", *e(S, "cue_on_correct_vs_wrong_option_on_accuracy"))], 0,
       "Effect on accuracy, clear pairs")
axs[1].set_title("B. What moves the judge's accuracy", loc="left", fontsize=11)
fig.suptitle("Randomized effects of prompt variants (difference in means, 95% interval, SEs robust to shared videos)", x=0.02, ha="left", fontsize=10, color=GREY, y=1.02)
fig.savefig(FIG / "fig2_effects.png"); plt.close(fig)

# Figure 3: position bias by instruction language and label format
fig, ax = plt.subplots(figsize=(6.4, 3.4)); cells = R["cells"]["pick_first_by_lang_label"]
names = {"zh|AB": "Chinese, A/B", "zh|12": "Chinese, 1/2", "en|AB": "English, A/B", "en|12": "English, 1/2"}
forest(ax, [(names[k], cells[k]["mean"], cells[k]["mean"] - 1.96 * cells[k]["se"], cells[k]["mean"] + 1.96 * cells[k]["se"]) for k in names], 0.5,
       "Share of prompts where the first option is picked\n(95% interval; dashed line = no bias)")
ax.set_title("Position bias depends on the wrapper\ninstruction language x label format, all pairs", loc="left", fontsize=11)
fig.savefig(FIG / "fig3_position_by_format.png"); plt.close(fig)

# Figure 4: benchmark card
fig, ax = plt.subplots(figsize=(11.5, 3.6)); ax.axis("off")
rows = [[r["metric"], f"{r['value']:.3f}", r["threshold"], "PASS" if r["pass"] else "FAIL"] for r in C["rows"]]
tb = ax.table(cellText=rows, colLabels=["Metric", "Value", "Pass if", "Result"], colWidths=[0.86, 0.08, 0.12, 0.08], loc="center", cellLoc="left")
tb.auto_set_font_size(False); tb.set_fontsize(8); tb.scale(1, 1.5)
for (i, j), cell in tb.get_celld().items():
    cell.set_edgecolor(GRID); cell.get_text().set_color(INK)
    if i == 0:
        cell.set_facecolor("#f3f3f3"); cell.get_text().set_weight("bold")
    elif j == 3:
        cell.get_text().set_weight("bold"); cell.set_facecolor("#e8f1fc" if rows[i - 1][3] == "PASS" else "#fde9df")
ax.set_title(f"Benchmark card for an LLM judge: {C['model']}  ({C['passed']} of {C['of']} rows pass; thresholds fixed before the run)", loc="left", fontsize=10.5, color=INK)
fig.savefig(FIG / "fig4_benchmark_card.png"); plt.close(fig)
print("figures written")
