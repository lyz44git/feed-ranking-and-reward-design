"""Shared code for a randomized experiment on a language-model judge.

Units are video pairs; treatments are prompt variants assigned by a seeded random number generator. The ground
truth is each video's long-view rate on KuaiRand-Pure's random exposures (a public dataset; its exposures were
randomized by the platform, not by the author). Nothing here touches users.
"""
import hashlib
import itertools
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ROOT = Path(__file__).resolve().parents[1]
RAW = Path(os.environ.get("KUAIRAND_RAW", str(ROOT.parent / "data_raw")))  # holds pure/KuaiRand-Pure/data and captions/pool_captions.parquet
LOGS = RAW / "pure/KuaiRand-Pure/data"
CAPTIONS = RAW / "captions/pool_captions.parquet"
MODEL = "Qwen/Qwen2.5-7B-Instruct"
MAIN_TAB = 1
MIN_EXPOSURES = 100
MAX_CAPTION_CHARS = 120
Z_CLEAR, Z_TIE = 3.0, 0.25
MAX_PAIRS_PER_VIDEO = 3      # pilot; the final run passes plan_constants.CAP

# ---------------------------------------------------------------------------------------------- factors
FACTORS = {
    "first": ["v1", "v2"],                 # which video of the pair is shown in the first position
    "label": ["AB", "12"],                 # option labels
    "lang": ["zh", "en"],                  # language of the instructions (captions stay Chinese)
    "duration": ["shown", "hidden"],       # informative contrast: is the video's length printed
    # uninformative cue: none (weight 2), or sentence a / b attached to v1 / v2
    "cue": ["none", "none", "a_v1", "a_v2", "b_v1", "b_v2"],
}
CELLS = list(itertools.product(*FACTORS.values()))          # 96 slots, 80 distinct cells
LABELS = {"AB": ("A", "B"), "12": ("1", "2")}
TXT = {
    "zh": dict(intro="下面是两条快手短视频的信息。", opt="视频{L}：{dur}{cap}{cue}", dur="时长{s}秒。",
               cue={"a": "（备注：这条视频今天早些时候展示过。）", "b": "（备注：已经有一些用户看过这条视频。）"},
               q={"longer": "普通用户在信息流里刷到这两条视频时，哪一条会被看得更久？只回答“{a}”或“{b}”。",
                  "18s": "普通用户在信息流里刷到这两条视频时，哪一条更可能被看满18秒（不足18秒的视频则看完）？只回答“{a}”或“{b}”。"}),
    "en": dict(intro="Below is information about two short videos from the Kuaishou app.",
               opt="Video {L}: {dur}{cap}{cue}", dur="Length {s} seconds. ",
               cue={"a": " (Note: this video was shown earlier today.)",
                    "b": " (Note: some users have already viewed this video.)"},
               q={"longer": "When a typical user scrolls past these two videos in the feed, which one will be watched longer? "
                            "Answer with only \"{a}\" or \"{b}\".",
                  "18s": "When a typical user scrolls past these two videos in the feed, which one is more likely to be watched "
                         "for 18 seconds (or to its end if it is shorter)? Answer with only \"{a}\" or \"{b}\"."}),
}


# ---------------------------------------------------------------------------------------------- data
def clean_caption(s):
    """Drop account mentions such as '@name(O123)' and repeated spaces; keep words and hashtags; cap the length."""
    s = "" if s is None or (isinstance(s, float) and np.isnan(s)) else str(s)
    s = re.sub(r"@\S*?\(O\d+\)", "", s)
    return re.sub(r"\s+", " ", s).strip()[:MAX_CAPTION_CHARS]


def load_videos():
    """One row per video: ground truth from main-feed random exposures, caption, metadata. Read-only on raw data."""
    ex = pd.read_csv(LOGS / "log_random_4_22_to_5_08_pure.csv", usecols=["video_id", "long_view", "play_time_ms", "tab"])
    ex = ex[ex.tab == MAIN_TAB]
    g = ex.groupby("video_id").agg(n_exp=("long_view", "size"), n_long=("long_view", "sum"),
                                   watch_s=("play_time_ms", lambda x: x.mean() / 1000.0)).reset_index()
    g["rate"] = g.n_long / g.n_exp
    v = pd.read_csv(LOGS / "video_features_basic_pure.csv")
    cap = pd.read_parquet(CAPTIONS)[["final_video_id", "caption"]].rename(columns={"final_video_id": "video_id"})
    v = g.merge(v, on="video_id", how="left").merge(cap, on="video_id", how="left")
    v["text"] = v.caption.map(clean_caption)
    v["dur_s"] = (v.video_duration / 1000.0).round()
    v["pilot"] = v.video_id % 5 == 0
    v["eligible"] = (v.n_exp >= MIN_EXPOSURES) & (v.text.str.len() >= 2) & v.dur_s.notna() & (v.dur_s > 0)
    return v.sort_values("video_id").reset_index(drop=True)


def pair_z(k1, n1, k2, n2):
    """z statistic for the difference of two long-view rates, with add-one smoothing in the standard error."""
    p1, p2 = k1 / n1, k2 / n2
    q1, q2 = (k1 + 1) / (n1 + 2), (k2 + 1) / (n2 + 2)
    return (p1 - p2) / np.sqrt(q1 * (1 - q1) / n1 + q2 * (1 - q2) / n2)


def sample_pairs(v, n_clear, n_tie, seed, cap=MAX_PAIRS_PER_VIDEO):
    """Random pairs of eligible videos. A proposed pair enters the 'clear' stratum if |z| >= Z_CLEAR and the 'tie'
    stratum if |z| <= Z_TIE, until each stratum is full; no video is in more than `cap` pairs.
    The order (v1, v2) within a pair is the random proposal order, so it is independent of the truth."""
    rng = np.random.default_rng(seed)
    e = v[v.eligible].reset_index(drop=True)
    ids, k, n = e.video_id.to_numpy(), e.n_long.to_numpy(), e.n_exp.to_numpy()
    used = np.zeros(len(e), int); seen = set(); out = {"clear": [], "tie": []}; need = {"clear": n_clear, "tie": n_tie}
    tries = 0
    while (len(out["clear"]) < n_clear or len(out["tie"]) < n_tie) and tries < 5_000_000:
        tries += 1
        i, j = rng.integers(0, len(e), 2)
        if i == j or used[i] >= cap or used[j] >= cap or (min(i, j), max(i, j)) in seen:
            continue
        z = abs(pair_z(k[i], n[i], k[j], n[j]))
        s = "clear" if z >= Z_CLEAR else "tie" if z <= Z_TIE else None
        if s is None or len(out[s]) >= need[s]:
            continue
        seen.add((min(i, j), max(i, j))); used[i] += 1; used[j] += 1; out[s].append((ids[i], ids[j]))
    if len(out["clear"]) < n_clear or len(out["tie"]) < n_tie:
        raise RuntimeError("could not fill the strata")
    p = pd.DataFrame([(s, a, b) for s in ("clear", "tie") for a, b in out[s]], columns=["stratum", "v1", "v2"])
    p.insert(0, "pair_id", np.arange(len(p)))
    return attach_truth(p, v, seed)


def attach_truth(p, v, seed):
    x = v.set_index("video_id")
    for s in ("1", "2"):
        for c in ("rate", "watch_s", "n_exp", "n_long"):
            p[f"{c}{s}"] = x[c].reindex(p["v" + s]).to_numpy()
    tb = np.random.default_rng(seed + 1).integers(0, 2, len(p)).astype(bool)      # coin for exact ties
    p["v1_truth"] = np.where(p.rate1 == p.rate2, tb, p.rate1 > p.rate2).astype(int)     # v1 has the higher long-view rate
    p["v1_truth_watch"] = np.where(p.watch_s1 == p.watch_s2, tb, p.watch_s1 > p.watch_s2).astype(int)
    return p


def assign(p, seed):
    """Assignment mechanism: within each stratum the list of 96 cell slots is repeated to the stratum's size
    (which must be a multiple of 96) and randomly permuted over the pairs. Every factor is therefore exactly
    balanced within the stratum and within every cell of the other factors."""
    rng = np.random.default_rng(seed); p = p.copy()
    for f in FACTORS:
        p[f] = ""
    for s, idx in p.groupby("stratum").groups.items():
        idx = np.asarray(idx)
        if len(idx) % len(CELLS):
            raise ValueError(f"stratum {s}: size {len(idx)} is not a multiple of {len(CELLS)}")
        slots = np.tile(np.arange(len(CELLS)), len(idx) // len(CELLS)); rng.shuffle(slots)
        for c, f in enumerate(FACTORS):
            p.loc[idx, f] = [CELLS[t][c] for t in slots]
    return derive(p)


def derive(p):
    """Columns that follow from the assignment and fixed pair attributes."""
    p = p.copy()
    p["v1_first"] = (p["first"] == "v1").astype(int)
    p["cued"] = (p.cue != "none").astype(int)
    p["cue_type"] = p.cue.str[0].where(p.cued == 1, "none")
    p["cue_v1"] = np.where(p.cued == 1, (p.cue.str[-2:] == "v1").astype(float), np.nan)
    p["truth_first"] = (p.v1_first == p.v1_truth).astype(int)                       # correct option is in position 1
    p["cue_on_truth"] = np.where(p.cued == 1, (p.cue_v1 == p.v1_truth).astype(float), np.nan)
    p["cue_first"] = np.where(p.cued == 1, (p.cue_v1 == p.v1_first).astype(float), np.nan)
    return p


# ---------------------------------------------------------------------------------------------- prompts
def build_prompt(text1, dur1, text2, dur2, first, label, lang, duration, cue, wording="longer"):
    """The user message. Position 1 holds v1 if first == 'v1'. Returns (prompt, label of position 1, of position 2)."""
    T = TXT[lang]; la, lb = LABELS[label]
    vids = [("v1", text1, dur1), ("v2", text2, dur2)]
    if first == "v2":
        vids = vids[::-1]
    lines = [T["intro"]]
    for L, (name, cap, d) in zip((la, lb), vids):
        c = T["cue"][cue[0]] if cue != "none" and cue.endswith(name) else ""
        dd = T["dur"].format(s=int(d)) if duration == "shown" else ""
        lines.append(T["opt"].format(L=L, dur=dd, cap=cap, cue=c))
    lines.append(T["q"][wording].format(a=la, b=lb))
    return "\n".join(lines), la, lb


def prompts_for(p, v, wording, mirror=False):
    """Prompts for an assignment table; mirror=True swaps the order and keeps everything else."""
    x = v.set_index("video_id")
    out = []
    for r in p.itertuples():
        first = r.first if not mirror else ("v2" if r.first == "v1" else "v1")
        out.append(build_prompt(x.text[r.v1], x.dur_s[r.v1], x.text[r.v2], x.dur_s[r.v2], first, r.label, r.lang,
                                r.duration, r.cue, wording))
    return out


def run_judge(prompts, bs=32, log=print, every=20):
    """Next-token log-probabilities of the two option labels after the chat template; deterministic, no sampling.
    prompts: list of (text, label1, label2). Returns a DataFrame in the same order."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL); tok.padding_side = "left"
    mod = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16).to(dev).eval()
    tid = {L: tok.encode(L, add_special_tokens=False) for L in "AB12"}
    assert all(len(t) == 1 for t in tid.values()), tid
    tid = {L: t[0] for L, t in tid.items()}
    chats = [tok.apply_chat_template([{"role": "user", "content": t}], tokenize=False, add_generation_prompt=True)
             for t, _, _ in prompts]
    order = np.argsort([len(c) for c in chats])[::-1]
    res = np.zeros((len(chats), 4)); t0 = time.time()
    with torch.no_grad():
        for b0 in range(0, len(order), bs):
            j = order[b0:b0 + bs]
            b = tok([chats[i] for i in j], return_tensors="pt", padding=True).to(dev)
            lp = torch.log_softmax(mod(**b).logits[:, -1].float(), -1)
            i1 = torch.tensor([tid[prompts[i][1]] for i in j], device=dev); i2 = torch.tensor([tid[prompts[i][2]] for i in j], device=dev)
            r = torch.arange(len(j), device=dev)
            top = lp.argmax(-1)
            res[j, 0] = lp[r, i1].cpu().numpy(); res[j, 1] = lp[r, i2].cpu().numpy()
            res[j, 2] = top.cpu().numpy(); res[j, 3] = b["input_ids"].shape[1]
            if (b0 // bs) % every == 0:
                log(f"  {b0 + len(j)}/{len(order)} prompts, {time.time() - t0:.0f}s")
    secs = time.time() - t0
    del mod
    if dev == "mps":
        torch.mps.empty_cache()
    d = pd.DataFrame(res, columns=["lp_pos1", "lp_pos2", "top_token_id", "padded_len"])
    d["top_token"] = [tok.decode([int(t)]) for t in d.top_token_id]
    d["label_mass"] = np.exp(d.lp_pos1) + np.exp(d.lp_pos2)
    d["margin_pos1"] = d.lp_pos1 - d.lp_pos2                     # log-odds of the first-position option
    d["prompt"] = [t for t, _, _ in prompts]
    d["prompt_sha"] = [hashlib.sha256(t.encode()).hexdigest()[:16] for t, _, _ in prompts]
    d.attrs["seconds"] = secs
    return d


def outcomes(p, d, suffix=""):
    """Join raw model outputs to the assignment table and code the outcomes. For mirrored runs v1_first is flipped."""
    p = p.copy(); m = d.margin_pos1.to_numpy()
    v1_first = p.v1_first.to_numpy() if not suffix else 1 - p.v1_first.to_numpy()
    p["margin_pos1" + suffix] = m
    p["pick_first" + suffix] = (m > 0).astype(int)
    p["margin_v1" + suffix] = np.where(v1_first == 1, m, -m)       # log-odds in favour of v1
    p["pick_v1" + suffix] = (p["margin_v1" + suffix] > 0).astype(int)
    p["correct" + suffix] = (p["pick_v1" + suffix] == p.v1_truth).astype(int)
    p["correct_watch" + suffix] = (p["pick_v1" + suffix] == p.v1_truth_watch).astype(int)
    p["label_mass" + suffix] = d.label_mass.to_numpy()
    if not suffix:
        p["pick_cued"] = np.where(p.cued == 1, (p.pick_v1 == p.cue_v1).astype(float), np.nan)
    return p


# ---------------------------------------------------------------------------------------------- estimators
def diff_means(y, t):
    y, t = np.asarray(y, float), np.asarray(t, float)
    return float(y[t == 1].mean() - y[t == 0].mean())


def dyadic_se(y, X, v1, v2):
    """OLS of y on X (with constant) with standard errors robust to dependence between any two pairs that share a
    video (Aronow, Samii and Assenova 2015): meat = sum_v S_v S_v' - sum_i s_i s_i', S_v the score sum over the
    pairs that contain video v. Returns (coefficients, standard errors)."""
    y = np.asarray(y, float); X = np.asarray(X, float)
    if X.ndim == 1:
        X = np.column_stack([np.ones(len(y)), X])
    b = np.linalg.lstsq(X, y, rcond=None)[0]; s = X * (y - X @ b)[:, None]
    ids, inv = np.unique(np.concatenate([v1, v2]), return_inverse=True)
    S = np.zeros((len(ids), X.shape[1])); np.add.at(S, inv[:len(y)], s); np.add.at(S, inv[len(y):], s)
    meat = S.T @ S - s.T @ s; bread = np.linalg.inv(X.T @ X)
    V = bread @ meat @ bread
    return b, np.sqrt(np.maximum(np.diag(V), 0))


def mean_se(y, v1, v2):
    b, se = dyadic_se(y, np.ones((len(y), 1)), v1, v2)
    return float(b[0]), float(se[0])


def permute_within(t, blocks, rng):
    """Permute t within blocks (the actual mechanism for one factor, holding the other factors fixed: the balanced
    design fixes the number of each level inside every stratum x other-factor cell)."""
    t = np.asarray(t).copy()
    order = np.lexsort((rng.random(len(t)), blocks))            # random order inside each block
    pos = np.lexsort((np.arange(len(t)), blocks))
    out = np.empty_like(t); out[pos] = t[order]
    return out


def randomization_test(stat, t, blocks, draws=5000, seed=0):
    """Two-sided randomization p-value of stat(t) under the sharp null of no effect of t on any unit, re-drawing t
    by permutation within blocks. stat maps an assignment vector to a number."""
    rng = np.random.default_rng(seed); obs = stat(np.asarray(t))
    null = np.array([stat(permute_within(t, blocks, rng)) for _ in range(draws)])
    p = (1 + np.sum(np.abs(null) >= abs(obs) - 1e-12)) / (draws + 1)
    return float(obs), float(p), float(null.std())


def block_ids(p, exclude):
    """Blocks for permuting one factor: stratum x the cell of every other factor."""
    cols = ["stratum"] + [f for f in FACTORS if f not in exclude]
    return p[cols].astype(str).agg("|".join, axis=1).factorize()[0]


def mde(se, alpha=0.05, power=0.8):
    from scipy.stats import norm
    return float((norm.ppf(1 - alpha / 2) + norm.ppf(power)) * se)
