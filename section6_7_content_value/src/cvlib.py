"""Shared code for the two studies: paths, loading, sample definitions and the estimators.

Samples follow the earlier KuaiRand project: `pilot` users have user_id % 5 == 0 and are used only to choose
settings; `final` users are the rest. Within a sample, users are split 50/10/40 (seed 20261124) into
train / val / test; here train+val are the "choosing" users and test are the "held-out" users.
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = Path(os.environ.get(
    "KUAIRAND_DIR",
    str(ROOT.parent / "data_raw" / "KuaiRand-Pure" / "data")))
CACHE = ROOT / "cache"
OUT = ROOT / "out"
SEED = 20261124
MAIN_TAB = 1
DUR_EDGES = [7, 18, 60, 180]                     # seconds; same cut points as the earlier project
DUR_LABELS = ["<7s", "7-18s", "18-60s", "60-180s", ">=180s"]
USER_NUM = ["follow_user_num", "fans_user_num", "friend_user_num", "register_days"]
USER_FLAG = ["is_lowactive_period", "is_live_streamer", "is_video_author"]


# ------------------------------------------------------------------ samples and guards
def in_sample(user_id, sample):
    if sample not in ("pilot", "final"):
        raise ValueError(sample)
    u = np.asarray(user_id)
    return (u % 5 == 0) if sample == "pilot" else (u % 5 != 0)


def split_users(users, seed=SEED):
    """Deterministic 50 / 10 / 40 split of sorted user ids into train, val and test (same as the earlier project)."""
    users = np.sort(np.asarray(users))
    perm = np.random.default_rng(seed).permutation(len(users))
    part = np.empty(len(users), "U5")
    n_tr, n_va = int(0.5 * len(users)), int(0.1 * len(users))
    part[perm[:n_tr]] = "train"; part[perm[n_tr:n_tr + n_va]] = "val"; part[perm[n_tr + n_va:]] = "test"
    return dict(zip(users.tolist(), part.tolist()))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def guard(sample):
    """Refuse to touch the final users unless the analysis plan exists and matches its recorded hash."""
    if sample != "final":
        return
    plan, rec = ROOT / "design" / "analysis_plan.md", ROOT / "logs" / "plan_hash.txt"
    if not (plan.exists() and rec.exists()):
        raise SystemExit("final run refused: design/analysis_plan.md or logs/plan_hash.txt is missing")
    if sha256(plan) not in rec.read_text():
        raise SystemExit("final run refused: design/analysis_plan.md does not match the hash in logs/plan_hash.txt")


def save_json(obj, name, sample):
    p = OUT / sample; p.mkdir(parents=True, exist_ok=True)

    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (np.floating, float)):
            return None if not np.isfinite(o) else float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.bool_):
            return bool(o)
        if isinstance(o, np.ndarray):
            return clean(o.tolist())
        return o
    (p / name).write_text(json.dumps(clean(obj), indent=1))
    print("wrote", p / name)


# ------------------------------------------------------------------ loading
def load(sample):
    """Events (all logs), videos and users of a sample, from the parquet cache built by steps/s0_build_cache.py."""
    guard(sample)
    ev = pd.read_parquet(CACHE / "events.parquet")
    ev = ev[in_sample(ev.user_id.to_numpy(), sample)].reset_index(drop=True)
    vid = pd.read_parquet(CACHE / "videos.parquet")
    us = pd.read_parquet(CACHE / "users.parquet")
    us = us[in_sample(us.user_id.to_numpy(), sample)].reset_index(drop=True)
    parts = split_users(np.unique(ev.user_id.to_numpy()))
    ev["part"] = ev.user_id.map(parts)
    us["part"] = us.user_id.map(parts)
    ev["choose"] = ev.part.isin(["train", "val"])       # users used to estimate values and choose content
    ev["held"] = ev.part == "test"                      # users used only to evaluate
    return ev, vid, us


def user_covariates(us):
    """Numeric user covariate matrix (static profile features) and names."""
    one = [c for c in us.columns if c.startswith("onehot_feat")]
    X = us[USER_NUM + USER_FLAG + one].astype(float).copy()
    for c in USER_NUM:
        X[c] = np.log1p(X[c].clip(lower=0))
    X = X.fillna(-1.0)
    deg = pd.get_dummies(us.user_active_degree, prefix="deg").astype(float)
    deg = deg.loc[:, deg.sum() >= 30]
    if deg.shape[1] > 1:
        deg = deg.iloc[:, 1:]
    X = pd.concat([X, deg], axis=1)
    X.index = us.user_id.to_numpy()
    return X


# ------------------------------------------------------------------ estimators
def group_sums(codes, y, k):
    """Count, sum and sum of squares of y by integer group code."""
    n = np.bincount(codes, minlength=k).astype(float)
    s = np.bincount(codes, weights=y, minlength=k)
    ss = np.bincount(codes, weights=y * y, minlength=k)
    return n, s, ss


def eb_shrink(n, s, ss, w=None):
    """Empirical-Bayes (normal-normal, method of moments) shrinkage of group means.

    Each group g has n_g observations with mean m_g. The sampling variance of m_g is sigma2 / n_g with sigma2 the
    pooled within-group variance; the variance of true group means, tau2, is the variance of m_g across groups minus
    the mean sampling variance (floored at 0). Returns the posterior means, raw means, and the hyper-parameters.
    Groups with n = 0 get the prior mean. `w` (default: one per group with data) weights the prior mean and tau2.
    """
    n = np.asarray(n, float); s = np.asarray(s, float); ss = np.asarray(ss, float)
    has = n > 0
    m = np.where(has, s / np.maximum(n, 1), np.nan)
    df = (n[has] - 1).clip(min=0).sum()
    sigma2 = float((ss[has] - n[has] * m[has] ** 2).sum() / max(df, 1))
    w = has.astype(float) if w is None else np.where(has, w, 0.0)
    mu = float(np.nansum(w * np.where(has, m, 0)) / w.sum())
    se2 = np.where(has, sigma2 / np.maximum(n, 1), np.inf)
    tau2 = float(max((w[has] * ((m[has] - mu) ** 2 - se2[has])).sum() / w[has].sum(), 0.0))
    b = tau2 / (tau2 + se2)                              # 0 for empty groups
    post = np.where(has, mu + b * (np.where(has, m, mu) - mu), mu)
    return {"post": post, "raw": m, "mu": mu, "tau2": tau2, "sigma2": sigma2, "shrink": b}


def rankdata(a):
    from scipy.stats import rankdata as rd
    return rd(a)


def spearman(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return np.nan
    ra, rb = rankdata(a[ok]), rankdata(b[ok])
    if ra.std() == 0 or rb.std() == 0:
        return np.nan
    return float(np.corrcoef(ra, rb)[0, 1])


def top_set(score, share=0.1):
    """Indices of the top `share` of finite scores (ties broken by index, deterministic)."""
    score = np.asarray(score, float)
    ok = np.flatnonzero(np.isfinite(score))
    k = max(int(round(share * len(ok))), 1)
    order = ok[np.lexsort((ok, -score[ok]))]
    return order[:k]


def reallocate(rank_score, base_w, share):
    """Move `share` of exposure mass from the lowest-ranked groups to the highest-ranked groups.

    base_w: baseline exposure shares (sum to 1). Mass is removed from the bottom of the ranking until `share` is
    removed (the marginal group partially), and each top group is at most doubled, filling from the top until
    `share` is added (the marginal group partially). Returns the new weights (sum to 1).
    """
    base_w = np.asarray(base_w, float); rank_score = np.asarray(rank_score, float)
    order = np.lexsort((np.arange(len(base_w)), rank_score))          # ascending score
    new = base_w.copy()
    left = share
    for g in order:                                                    # remove from the bottom
        take = min(new[g], left); new[g] -= take; left -= take
        if left <= 1e-15:
            break
    left = share
    for g in order[::-1]:                                              # add to the top (at most doubling)
        add = min(base_w[g], left); new[g] += add; left -= add
        if left <= 1e-15:
            break
    return new


def demean_fe(M, fes, tol=1e-10, max_iter=500):
    """Residualize the columns of M on several sets of fixed effects by alternating projections."""
    M = np.array(M, float, copy=True)
    if M.ndim == 1:
        M = M[:, None]
    if not fes:
        return M - M.mean(0)
    codes = []
    for f in fes:
        _, c = np.unique(np.asarray(f), return_inverse=True)
        codes.append((c, np.bincount(c).astype(float)))
    for _ in range(max_iter):
        old = M.copy()
        for c, cnt in codes:
            for j in range(M.shape[1]):
                M[:, j] -= (np.bincount(c, weights=M[:, j]) / cnt)[c]
        if len(codes) == 1 or np.abs(M - old).max() < tol * (1 + np.abs(old).max()):
            break
    return M


def fe_ols(y, X, fes=(), cluster=None, names=None):
    """OLS of y on X with absorbed fixed effects and cluster-robust (CR1) standard errors.

    Returns dict with coef, se, t, n, n_clusters. Degrees of freedom are not adjusted for the absorbed effects
    beyond the CR1 factor G/(G-1); with tens of thousands of clusters this is immaterial.
    """
    y = np.asarray(y, float); X = np.asarray(X, float)
    if X.ndim == 1:
        X = X[:, None]
    Z = demean_fe(np.column_stack([y, X]), list(fes))
    yt, Xt = Z[:, 0], Z[:, 1:]
    XtX = Xt.T @ Xt
    beta = np.linalg.solve(XtX, Xt.T @ yt)
    e = yt - Xt @ beta
    if cluster is None:
        cluster = np.arange(len(y))
    _, cl = np.unique(np.asarray(cluster), return_inverse=True)
    G = cl.max() + 1
    S = np.zeros((G, Xt.shape[1]))
    for j in range(Xt.shape[1]):
        S[:, j] = np.bincount(cl, weights=Xt[:, j] * e, minlength=G)
    bread = np.linalg.inv(XtX)
    V = bread @ (S.T @ S) @ bread * (G / (G - 1))
    se = np.sqrt(np.diag(V))
    names = names or [f"x{j}" for j in range(Xt.shape[1])]
    return {"coef": dict(zip(names, beta.tolist())), "se": dict(zip(names, se.tolist())),
            "t": dict(zip(names, (beta / se).tolist())), "n": int(len(y)), "n_clusters": int(G),
            "V": V, "beta": beta, "resid_x": Xt, "resid_y": yt}


def wald(beta, V):
    """Joint Wald test that all coefficients are zero. Returns chi2 statistic, df, p-value."""
    from scipy.stats import chi2
    beta = np.asarray(beta, float)
    stat = float(beta @ np.linalg.pinv(V) @ beta)
    df = int(np.linalg.matrix_rank(V))
    return stat, df, float(chi2.sf(stat, df))


def loo_quality(user, video, y, n_video, prior_strength=None):
    """Leave-one-user-out video quality for each exposure row.

    For row (u, v): the mean of y over exposures of v to users other than u, shrunk toward the grand mean with
    weight n / (n + k) where k = sigma2 / tau2 from the full-sample empirical-Bayes fit (or `prior_strength`).
    Returns (quality per row, k, grand mean, lookup function for arbitrary (user, video) pairs).
    """
    from scipy import sparse
    user = np.asarray(user); video = np.asarray(video); y = np.asarray(y, float)
    ucodes, ui = np.unique(user, return_inverse=True)
    n, s, ss = group_sums(video, y, n_video)
    eb = eb_shrink(n, s, ss)
    k = prior_strength if prior_strength is not None else (eb["sigma2"] / eb["tau2"] if eb["tau2"] > 0 else np.inf)
    mu = eb["mu"]
    own_s = sparse.csr_matrix((y, (ui, video)), shape=(len(ucodes), n_video))
    own_n = sparse.csr_matrix((np.ones(len(y)), (ui, video)), shape=(len(ucodes), n_video))
    own_s.sum_duplicates(); own_n.sum_duplicates()

    def lookup(ui_rows, vids):
        os_ = np.asarray(own_s[ui_rows, vids]).ravel()
        on_ = np.asarray(own_n[ui_rows, vids]).ravel()
        nn = n[vids] - on_; sm = s[vids] - os_
        if np.isinf(k):
            return np.full(len(vids), mu)
        return (sm + k * mu) / (nn + k)
    return lookup(ui, video), k, mu, lookup, ui


def cluster_boot_indices(n_clusters, B, seed):
    rng = np.random.default_rng(seed)
    for _ in range(B):
        yield np.bincount(rng.integers(0, n_clusters, n_clusters), minlength=n_clusters).astype(float)


def pct_ci(draws, lo=2.5, hi=97.5):
    d = np.asarray(draws, float)
    return [float(np.nanpercentile(d, lo)), float(np.nanpercentile(d, hi))]


# ------------------------------------------------------------------ helpers shared by the Study A steps
def add_video_groups(vid):
    """Content-group columns on the video table. Rare levels (< 20 videos in the pool) are pooled into 'other'."""
    v = vid.copy()
    v["g_tag"] = v.tag1.astype(int).astype(str).replace({"-1": "none"})
    v["g_upload"] = v.upload_type.fillna("UNKNOWN").astype(str)
    v["g_type"] = v.video_type.fillna("UNKNOWN").astype(str)
    v["g_music"] = v.music_type.map(lambda x: "none" if pd.isna(x) else str(int(x)))
    v["g_dur"] = np.array(DUR_LABELS)[np.digitize(v.dur_s.fillna(0).to_numpy(), DUR_EDGES)]
    for c in ["g_tag", "g_upload", "g_type", "g_music"]:
        cnt = v[c].value_counts()
        v[c] = v[c].where(v[c].map(cnt) >= 20, "other")
    return v


GROUPINGS = {"tag": "g_tag", "upload_type": "g_upload", "video_type": "g_type", "duration": "g_dur", "music_type": "g_music"}


def feed_rows(ev, window="all"):
    """Main-feed standard (non-random) exposures. window='all' uses 9 Apr-8 May; 'post' only 22 Apr-8 May."""
    m = (ev.is_rand == 0) & (ev.tab == MAIN_TAB)
    if window == "post":
        m &= ev.src == "std_post"
    return m.to_numpy()


def random_rows(ev):
    return ((ev.is_rand == 1) & (ev.tab == MAIN_TAB)).to_numpy()


class UnitSums:
    """Per-user x unit sufficient statistics, so that user-clustered bootstrap draws are matrix products."""

    def __init__(self, ui, unit, y, n_users, n_units):
        from scipy import sparse
        sh = (n_users, n_units)
        one = np.ones(len(y))
        self.N = sparse.csr_matrix((one, (ui, unit)), shape=sh)
        self.S = sparse.csr_matrix((y, (ui, unit)), shape=sh)
        self.SS = sparse.csr_matrix((y * y, (ui, unit)), shape=sh)

    def stats(self, w=None):
        """n, sum, sum of squares per unit, for user weights w (vector, or matrix with one column per draw)."""
        if w is None:
            w = np.ones(self.N.shape[0])
        return self.N.T @ w, self.S.T @ w, self.SS.T @ w


def jackknife_groups(n_clusters, G=50, seed=SEED + 7):
    """Random assignment of clusters (users) to G delete-one-group jackknife groups."""
    return np.random.default_rng(seed).integers(0, G, n_clusters)


def jackknife_se(thetas):
    """Delete-one-group jackknife standard error from the G leave-one-group-out estimates."""
    t = np.asarray(thetas, float); G = len(t)
    return float(np.sqrt((G - 1) / G * np.nansum((t - np.nanmean(t)) ** 2)))


def ci_normal(est, se):
    return [float(est - 1.96 * se), float(est + 1.96 * se)]


def reallocate_fast(rank_score, base_w, share):
    """Vectorized version of `reallocate` (same rule, same result)."""
    base_w = np.asarray(base_w, float); rank_score = np.asarray(rank_score, float)
    order = np.lexsort((np.arange(len(base_w)), rank_score))
    wa = base_w[order]
    before = np.cumsum(wa) - wa
    take = np.clip(share - before, 0, wa)
    wd = wa[::-1]; before_d = np.cumsum(wd) - wd
    add = np.clip(share - before_d, 0, wd)[::-1]
    new = np.empty_like(base_w); new[order] = wa - take + add
    return new


def fold_quality(user, video, y, n_video, n_folds=5, seed=SEED + 13):
    """Leave-fold-out video quality: users are split into folds, and the quality attached to a user's exposures is
    the shrunk mean of y over exposures of that video to users in the OTHER folds.

    A mean that includes the user's own exposures is mechanically related to the user's own taste. Leaving the
    user out removes that; leaving the user's whole fold out does too, and makes the quality the same function of
    the video for every user in a fold, so videos can be permuted across draws within a fold without recomputing it.
    Returns (Q[fold, video], fold of each row, fold of each unique user, unique users, prior strength k).
    """
    user = np.asarray(user); video = np.asarray(video); y = np.asarray(y, float)
    users, ui = np.unique(user, return_inverse=True)
    ufold = np.random.default_rng(seed).integers(0, n_folds, len(users))
    rfold = ufold[ui]
    eb = eb_shrink(*group_sums(video, y, n_video))
    k = eb["sigma2"] / eb["tau2"] if eb["tau2"] > 0 else np.inf
    Q = np.empty((n_folds, n_video))
    for f in range(n_folds):
        m = rfold != f
        n, s, _ = group_sums(video[m], y[m], n_video)
        mu = y[m].mean()
        Q[f] = mu if np.isinf(k) else (s + k * mu) / (n + k)
    return Q, rfold, ufold, users, k


def add_within_day(ev):
    """Add, to events sorted by user and time, what the user does later the same day and how soon the next event is.

    Needs columns user_id, day, time_ms, video_id, play (seconds). Adds after_n / after_w (events and watch seconds
    strictly later the same day), before_n (events strictly earlier the same day), next_gap_ms (time to the user's
    next logged event at a later timestamp, any day; NaN if none).
    """
    g = ev.groupby(["user_id", "day"], sort=False)
    n_day = g.video_id.transform("size"); w_day = g.play.transform("sum")
    ev["cum_n"] = g.cumcount() + 1; ev["cum_w"] = g.play.cumsum()
    gt = ev.groupby(["user_id", "day", "time_ms"], sort=False)
    n_le = gt.cum_n.transform("max"); w_le = gt.cum_w.transform("max"); n_same = gt.cum_n.transform("size")
    ev["after_n"] = n_day - n_le; ev["after_w"] = w_day - w_le; ev["before_n"] = n_le - n_same
    ut = ev[["user_id", "time_ms"]].drop_duplicates()
    ut["next_t"] = ut.groupby("user_id").time_ms.shift(-1)
    ev = ev.merge(ut, on=["user_id", "time_ms"], how="left")
    ev["next_gap_ms"] = ev.next_t - ev.time_ms
    return ev.drop(columns=["cum_n", "cum_w", "next_t"])
