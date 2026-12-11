"""Tests of the key estimators on synthetic data with known truth.  Run:  python -m pytest tests -q"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import cvlib as L


def test_eb_shrink_recovers_hyperparameters_and_beats_raw_means():
    rng = np.random.default_rng(0)
    K, tau, sigma = 3000, 2.0, 10.0
    truth = 5 + tau * rng.standard_normal(K)
    n = rng.integers(5, 60, K)
    g = np.repeat(np.arange(K), n)
    y = truth[g] + sigma * rng.standard_normal(len(g))
    eb = L.eb_shrink(*L.group_sums(g, y, K))
    assert abs(eb["mu"] - 5) < 0.15
    assert abs(eb["tau2"] - tau ** 2) < 0.6
    assert abs(eb["sigma2"] - sigma ** 2) < 3
    assert ((eb["post"] - truth) ** 2).mean() < ((eb["raw"] - truth) ** 2).mean()
    # more data -> less shrinkage
    assert eb["shrink"][n >= 50].mean() > eb["shrink"][n <= 10].mean()


def test_eb_shrink_empty_group_gets_prior_mean():
    eb = L.eb_shrink(np.array([0, 10, 10.]), np.array([0, 10, 30.]), np.array([0, 20, 100.]))
    assert eb["post"][0] == eb["mu"]


def test_fe_ols_matches_known_coefficient_and_dummy_regression():
    rng = np.random.default_rng(1)
    G, T = 400, 12
    u = np.repeat(np.arange(G), T); t = np.tile(np.arange(T), G)
    a_u = rng.standard_normal(G)[u]; b_t = rng.standard_normal(T)[t]
    x = 0.8 * a_u + rng.standard_normal(G * T)                    # regressor correlated with the user effect
    y = 0.5 * x + 2 * a_u + b_t + rng.standard_normal(G * T)
    r = L.fe_ols(y, x, fes=[u, t], cluster=u, names=["x"])
    assert abs(r["coef"]["x"] - 0.5) < 4 * r["se"]["x"]
    assert 0.01 < r["se"]["x"] < 0.03
    # same point estimate as OLS with explicit dummies
    D = np.column_stack([x, np.eye(G)[u], np.eye(T)[t][:, 1:]])
    b = np.linalg.lstsq(D, y, rcond=None)[0][0]
    assert abs(b - r["coef"]["x"]) < 1e-6
    # without the user effects the estimate is biased upward
    r0 = L.fe_ols(y, x, fes=[t], cluster=u, names=["x"])
    assert r0["coef"]["x"] > 1.0


def test_cluster_se_larger_than_naive_when_errors_are_clustered():
    rng = np.random.default_rng(2)
    G, T = 300, 20
    u = np.repeat(np.arange(G), T)
    x = rng.standard_normal(G)[u]                                 # regressor constant within cluster
    reps = []
    for _ in range(200):
        y = rng.standard_normal(G)[u] + rng.standard_normal(G * T)
        reps.append(L.fe_ols(y, x, cluster=u, names=["x"]))
    sd = np.std([r["coef"]["x"] for r in reps]); se = np.mean([r["se"]["x"] for r in reps])
    assert abs(se / sd - 1) < 0.15                                # clustered SE matches the true sampling spread


def test_reallocate_moves_mass_from_bottom_to_top():
    w = np.array([0.1, 0.2, 0.3, 0.4]); score = np.array([1.0, 4.0, 2.0, 3.0])
    new = L.reallocate(score, w, 0.15)
    assert np.allclose(new, [0.0, 0.35, 0.25, 0.4])              # 0.1 from the worst, 0.05 from the next; 0.15 to the best
    assert np.isclose(new.sum(), 1)
    rng = np.random.default_rng(3)
    for _ in range(50):
        w = rng.dirichlet(np.ones(30)); s = rng.standard_normal(30); sh = rng.uniform(0.01, 0.4)
        assert np.allclose(L.reallocate(s, w, sh), L.reallocate_fast(s, w, sh))
    # a ranking that knows the truth gains; a reversed ranking loses
    mu = rng.standard_normal(30)
    assert L.reallocate_fast(mu, w, 0.1) @ mu > w @ mu > L.reallocate_fast(-mu, w, 0.1) @ mu


def test_quality_measured_on_other_users_is_unrelated_to_own_taste():
    rng = np.random.default_rng(4)
    U, V, n = 2000, 300, 60000
    user = rng.integers(0, U, n); video = rng.integers(0, V, n)      # videos assigned at random
    taste = rng.standard_normal(U) * 5; qual = rng.standard_normal(V)
    y = 10 + taste[user] + qual[video] + rng.standard_normal(n)
    q, k, mu, lookup, ui = L.loo_quality(user, video, y, V, prior_strength=0.0)
    i = 123
    others = (video == video[i]) & (user != user[i])
    assert np.isclose(q[i], y[others].mean())
    # a video mean that includes the user's own rows is mechanically related to the user's own taste ...
    full = (np.bincount(video, weights=y) / np.bincount(video))[video]
    assert L.fe_ols(full, taste[user], cluster=user, names=["t"])["t"]["t"] > 5
    # ... the leave-one-user-out and leave-fold-out versions are not, and both still track true quality
    assert abs(L.fe_ols(q, taste[user], cluster=user, names=["t"])["t"]["t"]) < 3
    Q, rfold, ufold, users, k2 = L.fold_quality(user, video, y, V)
    qf = Q[rfold, video]
    assert abs(L.fe_ols(qf, taste[user], fes=[rfold], cluster=user, names=["t"])["t"]["t"]) < 3
    assert np.corrcoef(qf, qual[video])[0, 1] > 0.5 and np.corrcoef(q, qual[video])[0, 1] > 0.5


def test_random_exposure_recovers_value_that_selected_exposure_overstates():
    """Videos shown by a recommender to users who like them look better in the feed log than under random exposure."""
    rng = np.random.default_rng(5)
    U, V = 3000, 200
    qual = rng.standard_normal(V); niche = rng.uniform(0, 3, V)       # niche videos: liked a lot by few users
    match = rng.standard_normal((U, V))
    val = qual[None, :] + niche[None, :] * match                       # user-video value; mean over users = qual
    # random log
    ur, vr = rng.integers(0, U, 60000), rng.integers(0, V, 60000)
    yr = val[ur, vr] + rng.standard_normal(60000)
    # feed log: each user is shown the 10 videos with the highest value for them
    top = np.argsort(-val, axis=1)[:, :10]
    uf, vf = np.repeat(np.arange(U), 10), top.ravel()
    yf = val[uf, vf] + rng.standard_normal(len(uf))
    R = L.eb_shrink(*L.group_sums(vr, yr, V))["post"]
    F = L.eb_shrink(*L.group_sums(vf, yf, V))["post"]
    assert L.spearman(R, qual) > 0.9
    assert L.spearman(F, qual) < L.spearman(R, qual) - 0.2
    assert F.mean() > R.mean() + 1                                     # the feed log overstates the level


def test_jackknife_se_of_a_mean_matches_analytic():
    rng = np.random.default_rng(6)
    x = rng.standard_normal(5000); grp = L.jackknife_groups(5000, 50)
    se = L.jackknife_se([x[grp != g].mean() for g in range(50)])
    assert abs(se / (x.std() / np.sqrt(5000)) - 1) < 0.3


def test_spearman_and_top_set():
    a = np.array([1.0, 2, 3, 4, np.nan]); b = np.array([10.0, 20, 30, 40, 5])
    assert np.isclose(L.spearman(a, b), 1)
    assert set(L.top_set(np.array([5.0, 1, 9, np.nan, 7, 3, 2, 8, 6, 4]), 0.2).tolist()) == {2, 7}
