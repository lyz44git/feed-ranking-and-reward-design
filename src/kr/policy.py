"""Policies learned from logged exposures: contextual bandits run on the random exposures, and reward models fitted
to the standard feed under inverse-propensity and doubly robust objectives.

Every policy is a score of a (user, moment, video) triple. Its value is read as in `evaluate.py`: each test user's
random exposures are ranked by the score and the outcomes of the top share are pooled. Every random exposure has the
same propensity, one over the size of the pool, so this replay estimate needs no weights.
"""
import numpy as np
import scipy.sparse as sp

from . import data as kd, evaluate as ke

SEED = 20261207
COHORTS = 20          # groups of train users the bandits meet in turn
FOLDS = 5             # cross-fitting of the propensity and outcome models, by user
TAG_COLUMNS = slice(5, 10)   # the columns of data.history_aggregates that depend on the candidate's category


# ---- selection and policy value ---------------------------------------------------------------------------------

def top_mask(user, score, share=ke.TOP_SHARE):
    """Rows a policy shows: each user's top `share` of rows by score (at least one), ties broken by row order.
    Selects the same rows as evaluate.top_parts."""
    order = np.lexsort((np.arange(len(user)), -score, user))
    u = user[order]
    start = np.r_[0, np.flatnonzero(u[1:] != u[:-1]) + 1]; size = np.diff(np.r_[start, len(u)])
    rank = np.arange(len(u)) - np.repeat(start, size)
    k = np.maximum(1, np.array([int(round(share * n)) for n in size]))
    m = np.zeros(len(user), bool); m[order[rank < np.repeat(k, size)]] = True
    return m


def user_parts(user, mask, outcomes):
    """Per user, in the order of sorted user ids: the number of rows selected and the sum of each outcome over them."""
    _, g = np.unique(user, return_inverse=True); n = int(g.max()) + 1
    k = np.bincount(g, weights=mask, minlength=n)
    return k, {name: np.bincount(g, weights=np.where(mask, v, 0.0), minlength=n) for name, v in outcomes.items()}


def random_parts(user, outcomes, share=ke.TOP_SHARE):
    """Per user: the expected sums when the same number of the user's rows is drawn at random."""
    _, g = np.unique(user, return_inverse=True); n = int(g.max()) + 1
    size = np.bincount(g, minlength=n)
    k = np.maximum(1, np.array([int(round(share * x)) for x in size])).astype(float)
    return k, {name: k * np.bincount(g, weights=v, minlength=n) / size for name, v in outcomes.items()}


def explore_scores(user, score, epsilon, rng, share=ke.TOP_SHARE):
    """Epsilon-greedy over a list: each of a user's slots is filled, with probability epsilon, by one of the user's
    rows drawn at random, and otherwise by the best remaining row. Returned as scores for `top_mask`."""
    order = np.lexsort((rng.random(len(user)), user))
    u = user[order]
    start = np.r_[0, np.flatnonzero(u[1:] != u[:-1]) + 1]; size = np.diff(np.r_[start, len(u)])
    k = np.maximum(1, np.array([int(round(share * n)) for n in size]))
    e = rng.binomial(k, epsilon)
    rank = np.arange(len(u)) - np.repeat(start, size)
    out = np.asarray(score, float).copy(); out[order[rank < np.repeat(e, size)]] = np.inf
    return out


# ---- a linear model with one intercept per video ----------------------------------------------------------------

class HybridLinear:
    """Ridge regression of the reward on features shared by all videos plus one intercept per video: the hybrid model
    of LinUCB (Li et al. 2010, Algorithm 2, with the arm's own feature equal to one). The sums it keeps do not depend
    on the order of the updates."""

    def __init__(self, k, n_arms, ridge=1.0, ridge_arm=1.0):
        self.k, self.n_arms, self.ridge, self.ridge_arm = k, n_arms, ridge, ridge_arm
        self.Szz = np.zeros((k, k)); self.Szr = np.zeros(k)
        self.n = np.zeros(n_arms); self.B = np.zeros((n_arms, k)); self.b = np.zeros(n_arms)

    def update(self, Z, arm, r):
        Z = np.asarray(Z, np.float64); r = np.asarray(r, np.float64)
        M = sp.csr_matrix((np.ones(len(arm)), (arm, np.arange(len(arm)))), shape=(self.n_arms, len(arm)))
        self.Szz += Z.T @ Z; self.Szr += Z.T @ r
        self.n += np.asarray(M.sum(1)).ravel(); self.B += M @ Z; self.b += M @ r
        return self

    def solve(self):
        self.Aa = self.ridge_arm + self.n
        A0 = self.ridge * np.eye(self.k) + self.Szz - (self.B.T / self.Aa) @ self.B
        self.A0inv = np.linalg.inv(A0); self.A0inv = (self.A0inv + self.A0inv.T) / 2
        self.beta = self.A0inv @ (self.Szr - self.B.T @ (self.b / self.Aa))
        self.theta = (self.b - self.B @ self.beta) / self.Aa
        self.q = np.einsum("ij,ij->i", self.B @ self.A0inv, self.B)
        return self

    def mean(self, Z, arm):
        return Z @ self.beta + self.theta[arm]

    def variance(self, Z, arm):
        """Posterior variance of the prediction for unit noise: phi' (Phi'Phi + ridge)^-1 phi."""
        ZA = Z @ self.A0inv; a = self.Aa[arm]
        return (np.einsum("ij,ij->i", ZA, Z) - 2 * np.einsum("ij,ij->i", ZA, self.B[arm]) / a + 1 / a + self.q[arm] / a ** 2)

    def ucb(self, Z, arm, alpha):
        return self.mean(Z, arm) + alpha * np.sqrt(np.maximum(self.variance(Z, arm), 0))

    def sample(self, Z, arm, group, scale, rng):
        """Thompson sampling: one draw of the shared coefficients per group (user) from their posterior, and one
        draw of the video's intercept per row given those coefficients."""
        _, g = np.unique(group, return_inverse=True)
        L = np.linalg.cholesky(self.A0inv)
        beta = self.beta[None, :] + scale * rng.standard_normal((int(g.max()) + 1, self.k)) @ L.T
        bz = beta[g]; a = self.Aa[arm]
        theta = (self.b[arm] - np.einsum("ij,ij->i", self.B[arm], bz)) / a + scale * rng.standard_normal(len(arm)) / np.sqrt(a)
        return np.einsum("ij,ij->i", Z, bz) + theta


def linear_features(D, agg, fit_rows):
    """Features of the linear bandits for every event: the video (length, category, age, ad), the hour, the user's
    history summaries, and their products with the video's length. No outcome of the row itself is used; columns are
    standardized on `fit_rows`."""
    n = D.n
    logs = lambda x: np.sign(x) * np.log1p(np.abs(x))
    durb = np.eye(6)[D.durb][:, 1:]                                  # five length groups
    tag = np.zeros((n, len(D.tag_codes))); tag[np.arange(n), D.tag - 1] = 1
    ldur = np.log1p(D.dur) / 6
    cont = np.column_stack([ldur, np.log1p(np.maximum(D.age, 0)) / 8, logs(agg)])
    mu, sd = cont[fit_rows].mean(0), cont[fit_rows].std(0) + 1e-6
    cont = (cont - mu) / sd
    user_lv, user_play = cont[:, 2 + 2], cont[:, 2 + 3]              # the user's earlier long-view rate and mean play time
    hour = 2 * np.pi * D.hour / 24
    inter = np.column_stack([durb * user_lv[:, None], durb * user_play[:, None], user_lv * D.ad, cont[:, 0] * user_play])
    return np.column_stack([np.ones(n), durb, tag, D.ad, np.sin(hour), np.cos(hour), cont, inter]).astype(np.float64)


# ---- features of a (user, moment, video) triple with another video ----------------------------------------------

def video_table(D):
    """Length, category, ad flag and age of each video, indexed by its code (index 0 is unused)."""
    k = len(D.video_codes) + 1
    first = np.full(k, -1); first[D.vid[::-1]] = np.arange(D.n)[::-1]
    f = np.maximum(first, 0)
    return {"dur": D.dur[f], "tag": D.tag[f], "ad": D.ad[f], "age": D.age[f]}


def candidate_tag_history(D, rows, tags):
    """The category columns of data.history_aggregates for the events `rows`, had the candidate been of category
    `tags`: the user's earlier events in that category (count, long-view rate, valid-play rate, mean play time, share
    of the user's events)."""
    order = np.lexsort((D.time, D.tag, D.user))
    key = (D.user[order].astype(np.int64) * 10_000 + D.tag[order]) * D.n + order
    cs = lambda x: np.r_[0.0, np.cumsum(x[order].astype(np.float64))]
    q = D.user[rows].astype(np.int64) * 10_000 + np.asarray(tags, np.int64)
    lo, hi = np.searchsorted(key, q * D.n), np.searchsorted(key, q * D.n + rows)
    cnt = (hi - lo).astype(np.float64); tn = np.maximum(cnt, 1); cn = np.maximum(D.pos[rows], 1)
    part = lambda x: (cs(x)[hi] - cs(x)[lo]) / tn
    return np.column_stack([cnt, part(D.long_view), part(D.is_click), part(D.play), cnt / cn])


def tree_features(D, rate, agg, rows, vid=None, table=None):
    """The features of the trees with history summaries (steps/s1_baselines.py) for the events `rows`. With `vid`,
    the candidate video is replaced by another one, the user and the moment kept."""
    if vid is None:
        return np.column_stack([D.dur[rows], D.tag[rows], D.ad[rows], D.age[rows], rate[D.vid[rows]], D.hour[rows],
                                D.U[rows], agg[rows]]).astype(np.float32)
    a = agg[rows].astype(np.float64); a[:, TAG_COLUMNS] = candidate_tag_history(D, rows, table["tag"][vid])
    return np.column_stack([table["dur"][vid], table["tag"][vid], table["ad"][vid], table["age"][vid], rate[vid],
                            D.hour[rows], D.U[rows], a]).astype(np.float32)


RATE_COLUMN = 4       # position of the video's shrunk outcome rate in tree_features


# ---- weights -----------------------------------------------------------------------------------------------------

def inverse_odds(p_logged):
    """Weight of a logged exposure that makes the feed's exposures resemble uniform draws from the pool. A classifier
    told apart logged exposures and one uniform draw each; its odds for 'logged' estimate the feed's propensity times
    the size of the pool, and the weight is their inverse."""
    p = np.clip(p_logged, 1e-6, 1 - 1e-6)
    return (1 - p) / p


def effective_sample_size(w):
    return float(w.sum() ** 2 / (w ** 2).sum())


def weight_diagnostics(w, cap):
    wc = np.minimum(w, cap)
    return {"mean_before_clipping": float(w.mean()), "max_before_clipping": float(w.max()),
            "quantiles_before_clipping": {q: float(np.quantile(w, float(q))) for q in ("0.5", "0.9", "0.99", "0.999")},
            "effective_sample_share_before_clipping": effective_sample_size(w) / len(w),
            "clip": float(cap), "share_clipped": float((w > cap).mean()), "mean_after_clipping": float(wc.mean()),
            "effective_sample_share_after_clipping": effective_sample_size(wc) / len(w)}


def dr_target(q_logged, w, r):
    """Doubly robust pseudo-outcome of a logged exposure: the outcome model's prediction plus the weighted residual.
    A uniform draw keeps the outcome model's prediction."""
    return q_logged + w * (r - q_logged)


def counts_in_other_folds(video, fold, folds, n_videos):
    """Array [fold, video]: the number of rows of the video in the other folds."""
    c = np.zeros((folds, n_videos)); np.add.at(c, (fold, video), 1)
    return c.sum(0) - c


def user_folds(users, folds=FOLDS, seed=SEED):
    """Fold of each row, constant within a user."""
    uniq = np.unique(users); f = np.random.default_rng(seed).permutation(len(uniq)) % folds
    return f[np.searchsorted(uniq, users)]


def cohorts_of(users, cohorts=COHORTS, seed=SEED):
    """Cohort of each row: the users in a random order, cut into groups of equal size."""
    uniq = np.unique(users); perm = np.random.default_rng(seed).permutation(len(uniq))
    c = np.empty(len(uniq), int); c[perm] = np.arange(len(uniq)) * cohorts // len(uniq)
    return c[np.searchsorted(uniq, users)]
