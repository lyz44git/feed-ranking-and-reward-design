import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from kr import data as kd, evaluate as ke, policy as kp  # noqa: E402


def load_step(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "steps" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def events(n=600, users=25, videos=40, tags=5, seed=0):
    """A small set of events in the layout of data.prepare: sorted by user and time."""
    rng = np.random.default_rng(seed)
    user = np.sort(rng.integers(1, users + 1, n)) * 7
    D = SimpleNamespace(n=n, user=user, time=np.arange(n) * 1000, vid=rng.integers(1, videos + 1, n),
                        video_codes=np.arange(videos), tag_codes=np.arange(tags))
    video_tag = rng.integers(1, tags + 1, videos + 1); video_dur = rng.integers(5, 200, videos + 1).astype(float)
    D.tag = video_tag[D.vid]; D.dur = video_dur[D.vid]; D.durb = np.digitize(D.dur, [7, 18, 60, 180]) + 1
    D.ad = (D.vid % 9 == 0).astype(int); D.age = D.vid % 30
    D.long_view = rng.integers(0, 2, n); D.is_click = np.maximum(D.long_view, rng.integers(0, 2, n))
    D.play = rng.random(n) * 30; D.ratio = kd.watch_share(D.play, D.dur)
    D.ustart = kd.group_starts(user); D.pos = np.arange(n) - D.ustart
    D.gap = np.zeros(n, np.float32); D.hour = (np.arange(n) % 24).astype(np.float32)
    D.U = rng.normal(size=(n, 3)).astype(np.float32)
    D.outcomes = {"long_view": D.long_view.astype(np.float32), "watch_seconds": D.play.astype(np.float32)}
    return D


def test_top_mask_and_user_parts_match_the_policy_value_of_sections_1_to_3():
    rng = np.random.default_rng(3)
    user = np.repeat(np.arange(40), rng.integers(1, 30, 40)); n = len(user)
    score = np.round(rng.random(n), 1); O = {"y": rng.random(n)}                 # ties, broken by row order in both
    for share in (0.01, 0.1, 0.35, 1.0):
        k0, sums0, base0 = ke.top_parts(user, score, O, share)
        k1, sums1 = kp.user_parts(user, kp.top_mask(user, score, share), O)
        k2, base2 = kp.random_parts(user, O, share)
        assert np.array_equal(k0, k1) and np.array_equal(k0, k2)
        assert np.allclose(sums0["y"], sums1["y"]) and np.allclose(base0["y"], base2["y"])


def test_hybrid_linear_model_is_ridge_regression_with_one_intercept_per_video():
    rng = np.random.default_rng(0); n, k, arms = 400, 4, 6
    Z = rng.normal(size=(n, k)); arm = rng.integers(0, arms, n); r = rng.normal(size=n)
    m = kp.HybridLinear(k, arms, ridge=2.0, ridge_arm=3.0).update(Z[:150], arm[:150], r[:150]).update(Z[150:], arm[150:], r[150:]).solve()
    Phi = np.column_stack([Z, np.eye(arms)[arm]]); P = Phi.T @ Phi + np.diag(np.r_[np.full(k, 2.0), np.full(arms, 3.0)])
    coef = np.linalg.solve(P, Phi.T @ r)
    assert np.allclose(m.mean(Z, arm), Phi @ coef)
    assert np.allclose(m.variance(Z, arm), np.einsum("ij,jk,ik->i", Phi, np.linalg.inv(P), Phi))
    # the order of the updates does not matter, and an unseen video falls back on the shared coefficients
    m2 = kp.HybridLinear(k, arms, 2.0, 3.0).update(Z[::-1], arm[::-1], r[::-1]).solve()
    assert np.allclose(m.beta, m2.beta) and np.allclose(m.theta, m2.theta)
    m3 = kp.HybridLinear(k, arms + 1, 2.0, 3.0).update(Z, arm, r).solve()
    assert m3.theta[arms] == 0 and np.allclose(m3.mean(Z[:5], np.full(5, arms)), Z[:5] @ m3.beta)


def test_upper_confidence_bound_and_thompson_draws_centre_on_the_prediction():
    rng = np.random.default_rng(1); n, k, arms = 300, 3, 5
    Z = rng.normal(size=(n, k)); arm = rng.integers(0, arms, n); r = rng.normal(size=n)
    m = kp.HybridLinear(k, arms).update(Z, arm, r).solve(); group = np.repeat(np.arange(30), 10)
    assert np.allclose(m.ucb(Z, arm, 0.0), m.mean(Z, arm)) and (m.ucb(Z, arm, 1.0) > m.mean(Z, arm)).all()
    assert np.allclose(m.sample(Z, arm, group, 0.0, rng), m.mean(Z, arm))
    draws = np.stack([m.sample(Z, arm, group, 1.0, np.random.default_rng(s)) for s in range(3000)])
    assert np.abs(draws.mean(0) - m.mean(Z, arm)).max() < 0.02
    assert np.abs(draws.var(0) / m.variance(Z, arm) - 1).max() < 0.2            # the draws have the posterior variance


def test_epsilon_greedy_fills_each_users_list_and_explores_only_with_epsilon():
    rng = np.random.default_rng(2); user = np.repeat(np.arange(50), 20); score = rng.random(1000)
    greedy = kp.top_mask(user, score)
    assert np.array_equal(kp.top_mask(user, kp.explore_scores(user, score, 0.0, rng)), greedy)
    for eps in (0.3, 1.0):
        m = kp.top_mask(user, kp.explore_scores(user, score, eps, rng))
        assert np.array_equal(np.bincount(user[m]), np.bincount(user[greedy]))   # the same number shown to each user
        assert (m & greedy).sum() < greedy.sum()
    share = np.mean([score[kp.top_mask(user, kp.explore_scores(user, score, 1.0, rng))].mean() for _ in range(50)])
    assert abs(share - score.mean()) < 0.02                                       # with epsilon one, the choice ignores the score


def test_category_history_of_another_video_reads_only_the_users_earlier_events():
    D = events(); agg = kd.history_aggregates(D); rows = np.arange(D.n)
    own = kp.candidate_tag_history(D, rows, D.tag)
    assert np.allclose(own, agg[:, kp.TAG_COLUMNS], atol=1e-5)                   # the logged video: the columns the trees use
    rng = np.random.default_rng(5); other = rng.integers(1, len(D.tag_codes) + 1, D.n)
    got = kp.candidate_tag_history(D, rows, other)
    for i in rng.integers(0, D.n, 60):
        e = np.flatnonzero((D.user[:i] == D.user[i]) & (D.tag[:i] == other[i]))
        tn = max(len(e), 1)
        want = [len(e), D.long_view[e].sum() / tn, D.is_click[e].sum() / tn, D.play[e].sum() / tn, len(e) / max(D.pos[i], 1)]
        assert np.allclose(got[i], want)


def test_features_with_the_logged_video_substituted_equal_the_logged_features():
    D = events(); agg = kd.history_aggregates(D); rows = np.arange(D.n); table = kp.video_table(D)
    rate = np.random.default_rng(0).random(len(D.video_codes) + 1).astype(np.float32)
    a, b = kp.tree_features(D, rate, agg, rows), kp.tree_features(D, rate, agg, rows, D.vid, table)
    assert np.allclose(a, b, atol=1e-5)
    assert np.allclose(a, np.column_stack([kd.base_features(D, rate), agg]))     # the features of steps/s1_baselines.py
    assert np.allclose(a[:, kp.RATE_COLUMN], rate[D.vid])


def test_weights_are_inverse_odds_and_their_diagnostics():
    assert np.allclose(kp.inverse_odds(np.array([0.5, 0.8, 0.2])), [1.0, 0.25, 4.0])
    assert kp.effective_sample_size(np.ones(50)) == 50
    assert abs(kp.effective_sample_size(np.r_[1000.0, np.full(99, 1e-9)]) - 1) < 1e-6
    d = kp.weight_diagnostics(np.r_[np.ones(98), 30.0, 50.0], cap=20.0)
    assert d["share_clipped"] == 0.02 and abs(d["mean_after_clipping"] - 1.38) < 1e-12
    assert d["effective_sample_share_after_clipping"] > d["effective_sample_share_before_clipping"]


def test_doubly_robust_target():
    q, r = np.array([0.2, 0.7, 0.4]), np.array([1.0, 0.0, 1.0])
    assert np.allclose(kp.dr_target(q, np.zeros(3), r), q)                        # no weight: the outcome model
    assert np.allclose(kp.dr_target(q, np.ones(3), r), r)                         # weight one: the outcome
    assert np.allclose(kp.dr_target(r, np.full(3, 9.0), r), r)                    # a correct model: no correction
    # with the true propensity the weighted residual has mean zero, whatever the outcome model
    rng = np.random.default_rng(0); n = 200_000; e = rng.uniform(0.2, 0.9, n); shown = rng.random(n) < e
    truth = rng.random(n); out = (rng.random(n) < truth).astype(float); model = np.full(n, 0.9)
    est = np.where(shown, kp.dr_target(model, 1 / e, out), model).mean()
    assert abs(est - truth.mean()) < 0.01


def test_doubly_robust_loss_recovers_the_outcome_where_the_planned_regression_shrinks_the_correction():
    # two kinds of video, equally likely under uniform draws (u = 0.5); the feed shows kind 1 nine times in ten
    u, p, truth, q = 0.5, np.array([0.1, 0.9]), np.array([0.2, 0.6]), 0.4          # q: an outcome model that is wrong
    kind_logged = np.r_[np.zeros(200, int), np.ones(1800, int)]; kind_draw = np.r_[np.zeros(1000, int), np.ones(1000, int)]
    w = u / p[kind_logged]; r = truth[kind_logged]
    # the regression of the plan: logged exposures and draws together, each with its target
    target = np.r_[kp.dr_target(np.full(2000, q), w, r), np.full(2000, q)]; kind = np.r_[kind_logged, kind_draw]
    planned = np.array([target[kind == k].mean() for k in (0, 1)])
    assert np.allclose(planned, q + u / (u + p) * (truth - q)) and not np.allclose(planned, truth, atol=0.03)
    # the doubly robust loss: its minimizer is the outcome
    s7 = load_step("s7_policies")
    X = kind[:, None].astype(float); t = np.r_[w * (r - q), np.full(2000, q)]; logged = np.r_[np.ones(2000, bool), np.zeros(2000, bool)]
    m, base = s7.fit_dr_loss(X, t, logged, X, t, logged, n_jobs=1)
    assert np.allclose(base + m.predict(np.array([[0.0], [1.0]])), truth, atol=0.02)


def test_counts_in_other_folds_leave_out_the_rows_own_fold():
    video = np.array([1, 1, 1, 2, 2, 3]); fold = np.array([0, 1, 1, 0, 2, 2])
    c = kp.counts_in_other_folds(video, fold, 3, 4)
    assert c.shape == (3, 4) and (c[:, 0] == 0).all()
    assert list(c[:, 1]) == [2, 1, 3] and list(c[:, 2]) == [1, 2, 1] and list(c[:, 3]) == [1, 1, 0]


def test_folds_and_cohorts_keep_a_user_together():
    users = np.repeat(np.arange(200) * 3, 4)
    for part, groups in ((kp.user_folds(users), kp.FOLDS), (kp.cohorts_of(users), kp.COHORTS)):
        assert len(np.unique(part)) == groups
        assert all(len(np.unique(part[users == u])) == 1 for u in users[::40])
    assert np.bincount(kp.cohorts_of(users)).tolist() == [40] * kp.COHORTS        # 10 users of 4 rows in each cohort


def test_a_bandit_reads_only_the_outcomes_of_the_exposures_it_showed():
    s7 = load_step("s7_policies")
    D = events(n=4000, users=120, videos=60); y = D.outcomes["long_view"].astype(np.float64)
    agg = kd.history_aggregates(D); train = np.flatnonzero(D.user % 2 == 0); test = np.flatnonzero(D.user % 2 == 1)
    ev = s7.Evaluator(D, test); Z = kp.linear_features(D, agg, train)
    X = kp.tree_features(D, np.zeros(len(D.video_codes) + 1, np.float32), agg, np.arange(D.n))
    S = {**s7.SETTINGS, "cohorts": 5}
    for make in (lambda yy: (lambda: s7.LinearBandit(D, Z, "linucb", S)), lambda yy: (lambda: s7.LinearBandit(D, Z, "thompson", S)),
                 lambda yy: (lambda: s7.TreeBandit(D, X, yy, 0.1))):
        a = s7.run_bandit(D, make(y), train, y, test, ev, 0, [5])
        hidden = np.setdiff1d(train, a["shown"]); y2 = y.copy(); y2[hidden] = 1 - y2[hidden]; y2[test] = 1 - y2[test]
        b = s7.run_bandit(D, make(y2), train, y2, test, ev, 0, [5])
        assert len(a["shown"]) < 0.2 * len(train)
        assert np.array_equal(a["shown"], b["shown"]) and np.allclose(a["score"], b["score"])


# --- section 5 of the README against the result files -----------------------------------------------------------

import json  # noqa: E402
import re  # noqa: E402

# numbers in section 5 that are settings of the plan, list positions or references, not results
CONSTANTS = {"1", "2", "3", "5", "7", "10", "15", "20", "10%", "95%", "100", "500", "0.3", "0.1", "2010"}


def section5():
    t = (ROOT / "README.md").read_text()
    return " ".join(t[t.index("\n## 5. "):t.index("\n## 6. ")].split())


def numbers(text):
    """Number tokens of a text, without links, tags and code."""
    text = re.sub(r"<img[^>]*>|\]\([^)]*\)|`[^`]*`", " ", text)
    return {x.rstrip(",") for x in re.findall(r"(?<![\w.,])\d[\d,]*(?:\.\d+)?%?", text)}


def section5_claims():
    """Every result quoted in section 5, formatted from the result files as the README prints it."""
    R = json.loads((ROOT / "out" / "final" / "step7.json").read_text())
    R0 = json.loads((ROOT / "out" / "final" / "results.json").read_text())
    K = json.loads((ROOT / "out" / "final" / "step7_checks.json").read_text())
    V, D, O, B, C = (R["policy_value_top10pct"], R["difference_from_transformer"], R["other_differences"], R["bandits"],
                     R["standard_feed"])
    pct = lambda x, k=1: f"{100 * x:.{k}f}%"
    lv = lambda k: pct(V[k]["long_view"]["estimate"])
    sec = lambda k: f"{V[k]['watch_seconds']['estimate']:.1f}"

    def gap(d):                                  # size of a difference in points, and its interval from small to large
        lo, hi = sorted(abs(100 * x) for x in d["long_view"]["ci95"])
        return f"{abs(100 * d['long_view']['estimate']):.1f} points", f"({lo:.1f} to {hi:.1f})"

    seen = f"{B['runs']['linucb']['outcomes_seen']:,.0f}"; n_rand = f"{B['train_random_exposures']:,}"
    n_std = f"{C['standard_train_exposures']:,}"
    assert all(v["outcomes_seen"] == B["runs"]["linucb"]["outcomes_seen"] for v in B["runs"].values())
    first = [m["top10pct_long_view"]["estimate"] for m in R0["step1"]["models"].values()]
    P = C["propensity"]; W = P["weights_train"]; S = C["showing_at_random"]["long_view"]
    chk = C["usual_offline_check_with_weights"]; clips = C["policies_at_other_clips"]["100"]
    g_lin, g_ucb, g_pick = gap(D["linear_all_outcomes"]), gap(D["linucb"]), gap(O["linucb_minus_uniform_then_linear"])
    g_dr = gap(D["standard_dr"])
    # the checks run after the plan (steps/s8_checks.py)
    KO = K["same_number_of_outcomes"]; KV = KO["policy_value_top10pct"]; KS = K["standard_feed"]
    same = "transformer_on_exposures_shown_at_random"
    assert KO["outcomes_seen"] == B["runs"]["linucb"]["outcomes_seen"]
    g_same = gap(KO["differences"][f"linucb_minus_{same}"]); ex = KO["differences"]["linucb_minus_greedy_linear"]["long_view"]
    assert ex["ci95"][0] > 0
    g_explore = (f"{100 * ex['estimate']:.2f} points", f"({100 * ex['ci95'][0]:.2f} to {100 * ex['ci95'][1]:.2f})")
    klv = lambda variant, k: pct(KS[variant]["policy_value_top10pct"][k]["long_view"]["estimate"])
    free, other = "no_tree_limit", "no_tree_limit_counts_from_other_folds"
    kp_ = lambda variant: KS[variant]["standard_feed"]["propensity"]
    w_test = lambda variant: f"{kp_(variant)['weights_test_users']['mean_before_clipping']:.1f}"
    weighted = [v["policy_value_top10pct"][k]["long_view"]["estimate"] for v in KS.values() for k in ("standard_ips", "standard_dr", "standard_dr_loss")]
    assert max(weighted) < V["standard_unweighted"]["long_view"]["estimate"]
    for v in KS.values():                               # the weighted policies are losses against the unweighted trees in every variant
        assert all(d["long_view"]["ci95"][1] < 0 for d in v["difference_from_unweighted"].values())
    rates = [v["standard_feed"]["showing_at_random"]["long_view"][k]["estimate"] for v in KS.values() for k in ("self_normalized_ips", "doubly_robust")]
    gaps = [kp_(v)[c]["largest_gap"] for v in KS for c in ("calibration_train_out_of_fold", "calibration_test_users")]
    dr_trees = [v["standard_feed"]["trees"]["standard_dr_loss"] for v in KS.values()]
    claims = [
        f"long-viewed {lv('transformer')} of the time",
        f"Fitted to all {n_rand} outcomes of the train users' random exposures, it reaches {lv('linear_all_outcomes')}, "
        f"{g_lin[0]} below the Transformer {g_lin[1]}",
        f"({pct(min(first))} to {pct(max(first))})",
        f"LinUCB sees {seen} outcomes",
        f"reaches {lv('linucb')}, {g_ucb[0]} below the Transformer {g_ucb[1]}, with {sec('linucb')} seconds watched against "
        f"{sec('transformer')}",
        f"Thompson sampling reaches {lv('thompson')}, and the same model with no exploration {lv('greedy_linear')}",
        f"is worth {g_pick[0]} {g_pick[1]} over fitting the same model to as many exposures shown at random "
        f"({lv('uniform_then_linear')})",
        f"epsilon-greedy reaches {lv('epsilon_greedy_trees')}, against {lv('uniform_then_trees')} for trees fitted after random showing",
        f"long-viewed {pct(B['runs']['linucb']['long_view_of_exposures_shown_while_learning'])} of the time, against "
        f"{pct(B['runs']['uniform_then_linear']['long_view_of_exposures_shown_while_learning'])} for videos shown at random to the same users",
        f"the Transformer reaches {pct(KV[same]['long_view']['estimate'])}, {g_same[0]} below LinUCB {g_same[1]}",
        f"the exploration bonus accounts for {g_explore[0]} of that {g_explore[1]}",
        f"never shows {pct(P['share_of_pool_never_in_train_standard_feed'])} of the pool",
        f"Without the limit it stops between {min(kp_(free)['trees']['propensity']):,} and {max(kp_(free)['trees']['propensity']):,} trees, "
        f"and the two policies stay at {klv(free, 'standard_ips')} and {klv(free, 'standard_dr')}",
        f"the test users' weights averaged {w_test('as_planned')} before clipping",
        f"they average {w_test(other)}, and the policies reach {klv(other, 'standard_ips')} and {klv(other, 'standard_dr')}",
        f"reach {klv('as_planned', 'standard_dr_loss')} with the planned weights and {klv(other, 'standard_dr_loss')} with the other two changes",
        f"stay below the unweighted ones ({lv('standard_unweighted')})",
        f"stays between {pct(min(rates))} and {pct(max(rates))}",
        f"a limit of {K['propensity_tree_limit']:,} trees",
        f"stop after {min(dr_trees)} to {max(dr_trees)} trees",
        f"within {np.ceil(1000 * max(gaps)) / 10:.1f} points of the share logged",
        f"an AUC of {P['auc_logged_against_uniform_draws']:.2f}, and {pct(P['share_of_uniform_draws_with_weight_above_clip'], 0)} of the draws",
        f"Clipped at {R['settings']['clip']:g}, the inverse-propensity weights leave an effective sample of "
        f"{pct(W['effective_sample_share_after_clipping'], 0)} of the {n_std} exposures",
        f"{lv('standard_ips')} with inverse-propensity weights and {lv('standard_dr')} with the doubly robust correction, against "
        f"{lv('standard_unweighted')} unweighted and {lv('lgb_history_summaries')} for the same trees on random exposures",
        f"The doubly robust policy is {g_dr[0]} below the Transformer {g_dr[1]}",
        f"({pct(clips['standard_ips']['long_view'])} and {pct(clips['standard_dr']['long_view'])} at a clip of 100)",
        f"Videos shown at random are long-viewed {pct(S['random_exposures']['estimate'])} of the time",
        f"that rate is {pct(S['standard_feed_mean']['estimate'])} as logged, {pct(S['self_normalized_ips']['estimate'])} with "
        f"self-normalized weights and {pct(S['doubly_robust']['estimate'])} doubly robust",
        f"(AUC {chk['trained_on_standard_feed']['weighted_auc_on_standard_feed']:.3f} against "
        f"{chk['trained_on_random_exposures']['weighted_auc_on_standard_feed']:.3f})",
        f"at its limit of {max(P['trees']['propensity']):,} trees",
    ]
    table = [("Transformer of section 1", "transformer", f"{n_rand} random exposures"),
             ("Linear model of LinUCB, every outcome", "linear_all_outcomes", f"{n_rand} random exposures"),
             ("Trees of section 1", "lgb_history_summaries", f"{n_rand} random exposures"),
             ("LinUCB", "linucb", f"{seen} it chose to show"), ("Thompson sampling", "thompson", f"{seen} it chose to show"),
             ("Linear model, no exploration", "greedy_linear", f"{seen} it chose to show"),
             ("Linear model after random showing", "uniform_then_linear", f"{seen} shown at random"),
             ("Epsilon-greedy trees", "epsilon_greedy_trees", f"{seen} it chose to show"),
             ("Trees, no exploration", "greedy_trees", f"{seen} it chose to show"),
             ("Trees after random showing", "uniform_then_trees", f"{seen} shown at random"),
             ("Trees, standard feed, unweighted", "standard_unweighted", f"{n_std} standard-feed exposures"),
             ("Trees, standard feed, inverse propensity", "standard_ips", f"{n_std} standard-feed exposures"),
             ("Trees, standard feed, doubly robust", "standard_dr", f"{n_std} standard-feed exposures"),
             ("Shown at random", "shown_at_random", "")]
    row = lambda label, source, v: " ".join(f"| {label} | {source} | {pct(v['long_view']['estimate'])} ({pct(v['long_view']['ci95'][0])} to "
                                            f"{pct(v['long_view']['ci95'][1])}) | {v['watch_seconds']['estimate']:.1f} |".split())
    claims += [row(label, source, V[k]) for label, k, source in table]
    claims += [row("Transformer, as many outcomes (check)", f"{seen} shown at random", KV[same]),
               row("Trees, standard feed, doubly robust loss (check)", f"{n_std} standard-feed exposures",
                   KS["as_planned"]["policy_value_top10pct"]["standard_dr_loss"])]
    return R, R0, claims


def test_every_number_in_section_5_of_the_readme_comes_from_the_result_files():
    R, R0, claims = section5_claims(); text = section5()
    for c in claims:
        assert c in text, c
    unexplained = numbers(text) - set().union(*(numbers(c) for c in claims)) - CONSTANTS
    assert not unexplained, unexplained


def test_section_5_states_the_outcome_of_rule_5_and_the_shared_test_set():
    R, R0, _ = section5_claims(); rule = R["rule5"]
    assert rule["policies"] == ["linucb", "linear_all_outcomes", "standard_dr"] and rule["reference"] == "transformer"
    assert not rule["rule_met"] and not any(rule["gain"].values()) and all(rule["loss"].values())
    assert "All three fall below the Transformer" in section5()
    # the same test users, exposures and reference value as sections 1 to 3
    assert R["test"]["users"] == R0["test"]["users"] and R["test"]["random_exposures"] == R0["test"]["random_exposures"]
    a, b = R["policy_value_top10pct"]["transformer"], R0["step2"]["policy_value_top10pct"]["trained_on_random_exposures"]
    assert a["long_view"] == b["long_view"] and abs(a["watch_seconds"]["estimate"] - b["watch_seconds"]["estimate"]) < 1e-6
    for k in ("linucb", "linear_all_outcomes", "standard_dr"):
        assert R["difference_from_transformer"][k]["long_view"]["ci95"][1] < 0
