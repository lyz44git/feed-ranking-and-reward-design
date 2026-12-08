"""Step 7: policies learned from logged exposures, against the supervised rankers of step 1.

Usage: python steps/s7_policies.py <KuaiRand-Pure/data> --sample pilot|final
Needs the saved test scores of steps 1 and 2 in derived/<sample>/. Writes out/<sample>/step7.json.

A  The supervised rankers of step 1, from their saved scores.
B  Contextual bandits on the train users' random exposures. The users arrive in 20 cohorts. For each user the bandit
   ranks the user's random exposures and shows the top 10%; it sees the outcome of those exposures only, and is
   updated after each cohort. LinUCB and Thompson sampling on a linear model with one intercept per video;
   epsilon-greedy on the trees of step 1. After the last cohort each bandit ranks the test users' random exposures
   by its predicted reward.
C  Reward models fitted to the train users' standard-feed exposures: unweighted, weighted by inverse propensity, and
   on doubly robust pseudo-outcomes. The propensity model classifies each logged exposure against a video drawn
   uniformly from the pool for the same user and moment.
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import lightgbm as lgb
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from kr import data as kd, evaluate as ke, policy as kp  # noqa: E402

warnings.filterwarnings("ignore")
OUTCOMES = ["long_view", "watch_seconds"]
SUPERVISED = {"lgb_no_history": "s1_lgb_no_history.npy", "lgb_history_summaries": "s1_lgb_history_summaries.npy",
              "network_no_sequence": "s1_no_sequence__random_test.npy", "transformer": "s1_transformer__random_test.npy"}
REFERENCE = "transformer"                      # the ranker of sections 1 to 3
RULE5 = ("linucb", "linear_all_outcomes", "standard_dr")   # the learned policies the rule is applied to
SETTINGS = {"alpha": 0.3, "thompson_scale": 0.1, "epsilon": 0.1, "ridge": 1.0, "ridge_video": 5.0, "clip": 20.0,
            "seeds": 5, "cohorts": kp.COHORTS, "folds": kp.FOLDS, "checkpoints": [1, 2, 3, 5, 7, 10, 15, 20]}
LGB = dict(n_estimators=2000, learning_rate=0.04, num_leaves=47, min_child_samples=50, subsample=0.8, subsample_freq=1,
           colsample_bytree=0.8, random_state=kd.SEED, n_jobs=8, verbose=-1)          # as in steps/s1_baselines.py


def log(*a):
    print(*a, flush=True)


def fit_lgb(X, y, Xv, yv, w=None, wv=None, regression=False, n_jobs=LGB["n_jobs"], trees=LGB["n_estimators"]):
    m = (lgb.LGBMRegressor if regression else lgb.LGBMClassifier)(**{**LGB, "n_jobs": n_jobs, "n_estimators": trees})
    m.fit(X, y, sample_weight=w, eval_set=[(Xv, yv)], eval_sample_weight=None if wv is None else [wv],
          callbacks=[lgb.early_stopping(50, verbose=False)])
    return m


def fit_dr_loss(X, t, logged, Xv, tv, logged_v, n_jobs=LGB["n_jobs"]):
    """Trees under the doubly robust estimate of the squared error on uniform draws,
        sum over draws of (f - q)^2  -  2 x sum over logged exposures of weight x (outcome - q) x f,
    where q is the outcome model's prediction. t holds q for a draw and weight x (outcome - q) for a logged exposure.
    Its minimizer is the outcome itself when the weights are right, whatever q. Each leaf holds at least 50 draws."""
    base = float(t[~logged].mean())
    def objective(y, f):
        return np.where(logged, -t, f - t), np.where(logged, 0.0, 1.0)
    def loss(y, f):
        return "dr_loss", float((np.where(logged_v, -2 * tv * f, (f - tv) ** 2)).sum() / (~logged_v).sum()), False
    m = lgb.LGBMRegressor(**{**LGB, "n_jobs": n_jobs, "objective": objective, "min_child_weight": 50.0})
    m.fit(X, t, init_score=np.full(len(t), base), eval_set=[(Xv, tv)], eval_init_score=[np.full(len(tv), base)],
          eval_metric=loss, callbacks=[lgb.early_stopping(50, verbose=False)])
    return m, base


def predict(m, X):
    return (m.predict(X) if isinstance(m, lgb.LGBMRegressor) else m.predict_proba(X)[:, 1]).astype(np.float64)


class Evaluator:
    """Policy value on the test users' random exposures, with the per-user sums kept for paired intervals."""

    def __init__(self, D, rows):
        self.user = D.user[rows]; self.O = {k: D.outcomes[k][rows].astype(np.float64) for k in OUTCOMES}
        self.k, self.base = kp.random_parts(self.user, self.O)

    def parts(self, score):
        return kp.user_parts(self.user, kp.top_mask(self.user, score), self.O)[1]

    def value(self, sums):
        return {n: ke.bootstrap_ratio(sums[n], self.k) for n in OUTCOMES}

    def difference(self, a, b):
        return {n: ke.bootstrap_ratio_difference(a[n], self.k, b[n], self.k) for n in OUTCOMES}

    def point(self, sums):
        return {n: float(sums[n].sum() / self.k.sum()) for n in OUTCOMES}


def mean_parts(list_of_sums):
    return {n: np.mean([s[n] for s in list_of_sums], 0) for n in OUTCOMES}


# ---- B: bandits ---------------------------------------------------------------------------------------------------

class LinearBandit:
    def __init__(self, D, Z, kind, S):
        self.D, self.Z, self.kind, self.S = D, Z, kind, S
        self.m = kp.HybridLinear(Z.shape[1], len(D.video_codes) + 1, S["ridge"], S["ridge_video"]).solve()

    def act(self, rows, rng):
        Z, arm = self.Z[rows], self.D.vid[rows]
        if self.kind == "linucb":
            return self.m.ucb(Z, arm, self.S["alpha"])
        if self.kind == "greedy":
            return self.m.mean(Z, arm)
        if self.kind == "uniform":
            return rng.random(len(rows))
        return self.m.sample(Z, arm, self.D.user[rows], self.S["thompson_scale"], rng)

    def update(self, rows, y):
        self.m.update(self.Z[rows], self.D.vid[rows], y[rows]).solve()

    def greedy(self, rows):
        return self.m.mean(self.Z[rows], self.D.vid[rows])


class TreeBandit:
    """Epsilon-greedy on the trees of step 1. The video's outcome rate is computed from the outcomes the bandit has
    seen; early stopping uses one fifth of the users it has seen. With epsilon = 1 the exposures are shown at random
    and the trees are fitted afterwards."""

    def __init__(self, D, X, y, epsilon):
        self.D, self.X, self.y, self.epsilon = D, X, y, epsilon
        self.rows = np.zeros(0, int); self.model = None; self.stale = False

    def act(self, rows, rng):
        s = self.greedy(rows) if self.epsilon < 1 else np.zeros(len(rows))
        return kp.explore_scores(self.D.user[rows], s, self.epsilon, rng)

    def update(self, rows, y):
        self.rows = np.r_[self.rows, rows]; self.stale = True

    def features(self, rows):
        X = self.X[rows].copy(); X[:, kp.RATE_COLUMN] = self.rate[self.D.vid[rows]]
        return X

    def fit(self):
        r = self.rows; yy = self.y[r]; self.rate = kd.item_rate(self.D, r, self.y); X = self.features(r)
        held = (self.D.user[r] // 5) % 5 == 0
        if 0 < yy[held].sum() < held.sum() and 0 < yy[~held].sum() < (~held).sum():
            self.model = fit_lgb(X[~held], yy[~held], X[held], yy[held], n_jobs=4)
        else:
            self.model = lgb.LGBMClassifier(**{**LGB, "n_estimators": 50, "n_jobs": 4}).fit(X, yy)
        self.stale = False

    def greedy(self, rows):
        if self.stale:
            self.fit()
        return predict(self.model, self.features(rows))


def run_bandit(D, make, train_rows, y, test_rows, ev, seed, checkpoints, cohorts=kp.COHORTS):
    """One run: the cohorts in turn, then the learned policy on the test users. The first cohort is shown at random."""
    rng = np.random.default_rng(seed); policy = make()
    cohort = kp.cohorts_of(D.user[train_rows], cohorts, seed=kp.SEED + seed)
    n_c = int(cohort.max()) + 1; shown = picks = 0.0; curve = []; seen = 0; all_shown = []
    for c in range(n_c):
        rows = train_rows[cohort == c]
        s = rng.random(len(rows)) if c == 0 else policy.act(rows, rng)
        sel = rows[kp.top_mask(D.user[rows], s)]
        if c > 0:
            shown += float(y[sel].sum()); picks += len(sel)
        policy.update(sel, y); seen += len(sel); all_shown.append(sel)
        if c + 1 in checkpoints:
            curve.append((seen, ev.point(ev.parts(policy.greedy(test_rows)))["long_view"]))
    greedy = policy.greedy(test_rows)
    return {"greedy": ev.parts(greedy), "as_run": ev.parts(policy.act(test_rows, rng)), "score": greedy,
            "seen": seen, "reward_while_learning": shown / picks, "curve": curve, "shown": np.sort(np.concatenate(all_shown))}


def bandits(D, agg, ev, S, y):
    tr, te = kd.idx(D, "random", "train"), kd.idx(D, "random", "test")
    Z = kp.linear_features(D, agg, tr)
    X = kp.tree_features(D, np.zeros(len(D.video_codes) + 1, np.float32), agg, np.arange(D.n))
    makers = {"linucb": lambda: LinearBandit(D, Z, "linucb", S), "thompson": lambda: LinearBandit(D, Z, "thompson", S),
              "greedy_linear": lambda: LinearBandit(D, Z, "greedy", S), "uniform_then_linear": lambda: LinearBandit(D, Z, "uniform", S),
              "epsilon_greedy_trees": lambda: TreeBandit(D, X, y, S["epsilon"]),
              "greedy_trees": lambda: TreeBandit(D, X, y, 0.0), "uniform_then_trees": lambda: TreeBandit(D, X, y, 1.0)}
    res, parts, scores = {}, {}, {}
    for name, make in makers.items():
        t0 = time.time()
        runs = [run_bandit(D, make, tr, y, te, ev, seed, S["checkpoints"], S["cohorts"]) for seed in range(S["seeds"])]
        parts[name] = mean_parts([r["greedy"] for r in runs]); parts[name + "__exploring"] = mean_parts([r["as_run"] for r in runs])
        scores[name] = runs[0]["score"]
        res[name] = {"outcomes_seen": float(np.mean([r["seen"] for r in runs])),
                     "long_view_of_exposures_shown_while_learning": float(np.mean([r["reward_while_learning"] for r in runs])),
                     "by_seed_top10pct_long_view": [ev.point(r["greedy"])["long_view"] for r in runs],
                     "learning_curve": {"outcomes_seen": [float(np.mean([r["curve"][i][0] for r in runs])) for i in range(len(S["checkpoints"]))],
                                        "top10pct_long_view": [float(np.mean([r["curve"][i][1] for r in runs])) for i in range(len(S["checkpoints"]))]}}
        log(name, {k: v for k, v in res[name].items() if k != "learning_curve"}, f"({time.time() - t0:.0f}s)")
    # the same linear model given every outcome of the train users' random exposures, and its exploration rules
    full = kp.HybridLinear(Z.shape[1], len(D.video_codes) + 1, S["ridge"], S["ridge_video"]).update(Z[tr], D.vid[tr], y[tr]).solve()
    parts["linear_all_outcomes"] = ev.parts(full.mean(Z[te], D.vid[te])); scores["linear_all_outcomes"] = full.mean(Z[te], D.vid[te])
    parts["linear_all_outcomes__ucb"] = ev.parts(full.ucb(Z[te], D.vid[te], S["alpha"]))
    rng = np.random.default_rng(kp.SEED)
    parts["linear_all_outcomes__thompson"] = mean_parts([ev.parts(full.sample(Z[te], D.vid[te], D.user[te], S["thompson_scale"], rng))
                                                         for _ in range(S["seeds"])])
    info = {"train_random_exposures": int(len(tr)), "linear_features": int(Z.shape[1]), "videos": int(len(D.video_codes)),
            "runs": res}
    return info, parts, scores


# ---- C: the standard feed -----------------------------------------------------------------------------------------

def off_policy(D, agg, ev, S, y, der, propensity_trees=LGB["n_estimators"], counts_from_other_folds=False, dr_loss=False,
               keep=None):
    """The last four arguments are for steps/s8_checks.py; as given here they leave step 7 as it was planned.
    propensity_trees: the most trees the propensity model may grow. counts_from_other_folds: a train exposure's count
    of its video leaves out the exposure's own fold of users. dr_loss: adds a policy fitted with fit_dr_loss.
    keep: a dict that receives the propensities."""
    K = len(D.video_codes); table = kp.video_table(D); rng = np.random.default_rng(kp.SEED)
    st = {p: kd.idx(D, "standard", p) for p in ("train", "val", "test")}
    te = kd.idx(D, "random", "test")
    rows = np.concatenate([st["train"], st["val"], st["test"]]); n_tr, n_va = len(st["train"]), len(st["val"])
    part = np.r_[np.zeros(n_tr, int), np.ones(n_va, int), np.full(len(st["test"]), 2)]
    draw = rng.integers(1, K + 1, len(rows))                           # one uniform draw from the pool per logged exposure
    pop = np.log1p(np.bincount(D.vid[st["train"]], minlength=K + 1)).astype(np.float32)
    fold = np.full(len(rows), -1); fold[:n_tr] = kp.user_folds(D.user[st["train"]])
    zero = np.zeros(K + 1, np.float32)
    pop_logged, pop_draw = pop[D.vid[rows]], pop[draw]
    if counts_from_other_folds:                                        # scaled up to all train users
        other = kp.counts_in_other_folds(D.vid[st["train"]], fold[:n_tr], S["folds"], K + 1) * S["folds"] / (S["folds"] - 1)
        pop_logged[:n_tr] = np.log1p(other[fold[:n_tr], D.vid[st["train"]]]); pop_draw[:n_tr] = np.log1p(other[fold[:n_tr], draw[:n_tr]])
    XL = np.column_stack([kp.tree_features(D, zero, agg, rows), pop_logged])
    XD = np.column_stack([kp.tree_features(D, zero, agg, rows, draw, table), pop_draw])
    r = y[rows].astype(np.float64); tr_, va_, te_ = part == 0, part == 1, part == 2
    p_log = np.zeros(len(rows)); p_draw = np.zeros(len(rows)); q_log = np.zeros(len(rows)); q_draw = np.zeros(len(rows))
    trees = {"propensity": [], "outcome": []}
    for f in range(S["folds"]):
        fit = tr_ & (fold != f); out = tr_ & (fold == f)
        rate = kd.item_rate(D, rows[fit], y)
        XL[:, kp.RATE_COLUMN] = rate[D.vid[rows]]; XD[:, kp.RATE_COLUMN] = rate[draw]
        # propensity: logged against uniform draws
        m = fit_lgb(np.r_[XL[fit], XD[fit]], np.r_[np.ones(fit.sum()), np.zeros(fit.sum())],
                    np.r_[XL[va_], XD[va_]], np.r_[np.ones(va_.sum()), np.zeros(va_.sum())], trees=propensity_trees)
        trees["propensity"].append(int(m.best_iteration_))
        pl, pd_ = predict(m, XL), predict(m, XD)
        p_log[out] = pl[out]; p_draw[out] = pd_[out]
        p_log[~tr_] += pl[~tr_] / S["folds"]; p_draw[~tr_] += pd_[~tr_] / S["folds"]
        # outcome model: long view given user, moment and video, on logged exposures (no popularity column)
        m = fit_lgb(XL[fit, :-1], r[fit], XL[va_, :-1], r[va_])
        trees["outcome"].append(int(m.best_iteration_))
        ql, qd = predict(m, XL[:, :-1]), predict(m, XD[:, :-1])
        q_log[out] = ql[out]; q_draw[out] = qd[out]
        q_log[~tr_] += ql[~tr_] / S["folds"]; q_draw[~tr_] += qd[~tr_] / S["folds"]
        log(f"fold {f}: propensity trees {trees['propensity'][-1]}, outcome trees {trees['outcome'][-1]}")
    w = kp.inverse_odds(p_log); wc = np.minimum(w, S["clip"])
    odds_draw = 1 / kp.inverse_odds(p_draw)
    prop = {"videos_in_pool": int(K), "auc_logged_against_uniform_draws": float(roc_auc_score(np.r_[np.ones(n_tr), np.zeros(n_tr)], np.r_[p_log[tr_], p_draw[tr_]])),
            "trees": trees, "weights_train": kp.weight_diagnostics(w[tr_], S["clip"]),
            "share_of_uniform_draws_with_weight_above_clip": float((odds_draw[tr_] < 1 / S["clip"]).mean()),
            "share_of_pool_never_in_train_standard_feed": float((pop[1:] == 0).mean()),
            "clip_sensitivity": {str(c): {"share_clipped": float((w[tr_] > c).mean()),
                                          "effective_sample_share": kp.effective_sample_size(np.minimum(w[tr_], c)) / n_tr} for c in (5, 10, 20, 50, 100)}}
    log("propensity", json.dumps(prop)[:900])

    # policies: reward models on all train users' standard-feed exposures, features as the trees of step 1
    rate = kd.item_rate(D, st["train"], y)
    XL[:, kp.RATE_COLUMN] = rate[D.vid[rows]]; XD[:, kp.RATE_COLUMN] = rate[draw]
    Xte = kp.tree_features(D, rate, agg, te)
    F = slice(0, XL.shape[1] - 1)
    scores = {}; fitted = {}
    m = fit_lgb(XL[tr_, F], r[tr_], XL[va_, F], r[va_]); scores["standard_unweighted"] = predict(m, Xte); fitted["standard_unweighted"] = int(m.best_iteration_)
    m = fit_lgb(XL[tr_, F], r[tr_], XL[va_, F], r[va_], w=wc[tr_], wv=wc[va_]); scores["standard_ips"] = predict(m, Xte); fitted["standard_ips"] = int(m.best_iteration_)
    g = kp.dr_target(q_log, wc, r)
    m = fit_lgb(np.r_[XL[tr_, F], XD[tr_, F]], np.r_[g[tr_], q_draw[tr_]], np.r_[XL[va_, F], XD[va_, F]], np.r_[g[va_], q_draw[va_]], regression=True)
    scores["standard_dr"] = predict(m, Xte); fitted["standard_dr"] = int(m.best_iteration_)
    if dr_loss:
        a = wc * (r - q_log); lg_ = lambda k: np.r_[np.ones(k.sum(), bool), np.zeros(k.sum(), bool)]
        m, base = fit_dr_loss(np.r_[XL[tr_, F], XD[tr_, F]], np.r_[a[tr_], q_draw[tr_]], lg_(tr_),
                              np.r_[XL[va_, F], XD[va_, F]], np.r_[a[va_], q_draw[va_]], lg_(va_))
        scores["standard_dr_loss"] = base + predict(m, Xte); fitted["standard_dr_loss"] = int(m.best_iteration_)
    if keep is not None:
        keep.update(p_logged=p_log, p_draw=p_draw, part=part, weight=w, count_logged=np.expm1(pop_logged))
    log("policy trees", fitted)
    other_clips = {}
    for c in (5.0, 100.0):                                             # the same two policies at other clips
        wk = np.minimum(w, c); gk = kp.dr_target(q_log, wk, r)
        a = fit_lgb(XL[tr_, F], r[tr_], XL[va_, F], r[va_], w=wk[tr_], wv=wk[va_])
        b = fit_lgb(np.r_[XL[tr_, F], XD[tr_, F]], np.r_[gk[tr_], q_draw[tr_]], np.r_[XL[va_, F], XD[va_, F]], np.r_[gk[va_], q_draw[va_]], regression=True)
        other_clips[str(int(c))] = {"standard_ips": ev.point(ev.parts(predict(a, Xte))), "standard_dr": ev.point(ev.parts(predict(b, Xte)))}
    log("other clips", other_clips)

    # the usual offline check of step 2 (AUC on the test users' standard feed), with and without the weights
    check = {}
    for k, f in (("trained_on_random_exposures", "s1_transformer__standard_test.npy"), ("trained_on_standard_feed", "s2_trained_on_standard__standard_test.npy")):
        p = np.load(der / f)
        check[k] = {"auc_on_standard_feed": float(roc_auc_score(r[te_], p)),
                    "weighted_auc_on_standard_feed": float(roc_auc_score(r[te_], p, sample_weight=wc[te_]))}
    log("offline check", check)

    # check of the weights: the value of showing videos at random, estimated from the test users' standard feed from
    # the first random exposure on, against its value on their random exposures
    t0 = D.time[D.is_rand == 1].min(); sel = te_ & (D.time[rows] >= t0)
    u = D.user[rows][sel]; _, g_ = np.unique(u, return_inverse=True); nu = int(g_.max()) + 1
    per_user = lambda x: np.bincount(g_, weights=x, minlength=nu)
    one = per_user(np.ones(sel.sum())); ope = {"standard_feed_exposures": int(sel.sum()), "users": nu}
    for name in OUTCOMES:
        o = D.outcomes[name][rows][sel].astype(np.float64); e = {}
        e["standard_feed_mean"] = ke.bootstrap_ratio(per_user(o), one)
        e["ips"] = ke.bootstrap_ratio(per_user(wc[sel] * o), one)
        e["self_normalized_ips"] = ke.bootstrap_ratio(per_user(wc[sel] * o), per_user(wc[sel]))
        e["self_normalized_ips_unclipped"] = ke.bootstrap_ratio(per_user(w[sel] * o), per_user(w[sel]))
        if name == "long_view":
            e["outcome_model"] = ke.bootstrap_ratio(per_user(q_draw[sel]), one)
            e["doubly_robust"] = ke.bootstrap_ratio(per_user(q_draw[sel] + wc[sel] * (o - q_log[sel])), one)
        e["random_exposures"] = ke.bootstrap_ratio(ev.base[name], ev.k)
        ope[name] = e
    ope["weights"] = kp.weight_diagnostics(w[sel], S["clip"])
    log("value of showing at random, from the standard feed", {k: round(v["estimate"], 4) for k, v in ope["long_view"].items()})
    return {"standard_train_exposures": int(n_tr), "propensity": prop, "trees": fitted, "policies_at_other_clips": other_clips,
            "usual_offline_check_with_weights": check, "showing_at_random": ope}, scores


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("data_dir"); ap.add_argument("--sample", default="pilot")
    ap.add_argument("--settings", default=None, help="JSON overriding SETTINGS (pilot only)")
    ap.add_argument("--out", default="step7.json"); a = ap.parse_args()
    S = {**SETTINGS, **(json.loads(a.settings) if a.settings else {})}
    der = ROOT / "derived" / a.sample; out = ROOT / "out" / a.sample; out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    D = kd.prepare(a.data_dir, a.sample); y = D.outcomes["long_view"].astype(np.float64)
    agg = kd.history_aggregates(D); te = kd.idx(D, "random", "test"); ev = Evaluator(D, te)
    log(f"{a.sample}: {len(te)} random exposures of {len(ev.k)} test users; {int(ev.k.sum())} shown at the top 10%")
    parts = {"shown_at_random": ev.base}
    parts.update({k: ev.parts(np.load(der / f)) for k, f in SUPERVISED.items()})
    info_b, pb, sb = bandits(D, agg, ev, S, y); parts.update(pb)
    info_c, sc = off_policy(D, agg, ev, S, y, der); parts.update({k: ev.parts(v) for k, v in sc.items()})
    parts["standard_network"] = ev.parts(np.load(der / "s2_trained_on_standard__random_test.npy"))
    for k, v in {**sb, **sc}.items():
        np.save(der / f"s7_{k}.npy", v.astype(np.float32))

    R = {"sample": a.sample, "seed": kp.SEED, "settings": S,
         "test": {"users": int(len(ev.k)), "random_exposures": int(len(te)), "shown_top10pct": int(ev.k.sum())},
         "policy_value_top10pct": {k: ev.value(v) for k, v in parts.items()},
         "difference_from_transformer": {k: ev.difference(v, parts[REFERENCE]) for k, v in parts.items() if k != REFERENCE},
         "other_differences": {
             "linucb_minus_uniform_then_linear": ev.difference(parts["linucb"], parts["uniform_then_linear"]),
             "thompson_minus_uniform_then_linear": ev.difference(parts["thompson"], parts["uniform_then_linear"]),
             "epsilon_greedy_trees_minus_uniform_then_trees": ev.difference(parts["epsilon_greedy_trees"], parts["uniform_then_trees"]),
             "standard_ips_minus_standard_unweighted": ev.difference(parts["standard_ips"], parts["standard_unweighted"]),
             "standard_dr_minus_standard_unweighted": ev.difference(parts["standard_dr"], parts["standard_unweighted"]),
             "lgb_history_summaries_minus_standard_unweighted": ev.difference(parts["lgb_history_summaries"], parts["standard_unweighted"])},
         "bandits": info_b, "standard_feed": info_c}
    d = R["difference_from_transformer"]
    R["rule5"] = {"reference": REFERENCE, "policies": list(RULE5),
                  "gain": {k: bool(d[k]["long_view"]["ci95"][0] > 0) for k in RULE5},
                  "loss": {k: bool(d[k]["long_view"]["ci95"][1] < 0) for k in RULE5}}
    R["rule5"]["rule_met"] = bool(any(R["rule5"]["gain"].values()))
    R["seconds"] = round(time.time() - t0)
    (out / a.out).write_text(json.dumps(R, indent=1))
    r = lambda x: round(x, 4)
    log("value", {k: (r(v["long_view"]["estimate"]), r(v["watch_seconds"]["estimate"])) for k, v in R["policy_value_top10pct"].items()})
    log("difference from the transformer, long view", {k: (r(v["long_view"]["estimate"]), [r(x) for x in v["long_view"]["ci95"]]) for k, v in d.items()})
    log("rule 5", R["rule5"], "seconds", R["seconds"])


if __name__ == "__main__":
    main()
