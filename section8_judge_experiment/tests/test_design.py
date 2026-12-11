"""Tests of the assignment mechanism and the inference functions (no model, no raw data)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
import lib  # noqa: E402


def fake_pairs(n_clear=960, n_tie=192, seed=0):
    rng = np.random.default_rng(seed); n = n_clear + n_tie
    p = pd.DataFrame({"pair_id": np.arange(n), "stratum": ["clear"] * n_clear + ["tie"] * n_tie,
                      "v1": rng.integers(0, 800, n), "v2": rng.integers(800, 1600, n),
                      "v1_truth": rng.integers(0, 2, n), "v1_truth_watch": rng.integers(0, 2, n)})
    return p


def test_assignment_is_balanced_and_seeded():
    p = fake_pairs(); a = lib.assign(p, 7); b = lib.assign(p, 7); c = lib.assign(p, 8)
    assert a[list(lib.FACTORS)].equals(b[list(lib.FACTORS)])               # same seed, same table
    assert not a[list(lib.FACTORS)].equals(c[list(lib.FACTORS)])
    for s, d in a.groupby("stratum"):
        for f in ("first", "label", "lang", "duration"):
            assert d[f].value_counts().nunique() == 1 and d[f].nunique() == 2      # exactly half and half
        assert (d.cue == "none").mean() == 1 / 3
        assert d[d.cued == 1].cue.value_counts().nunique() == 1
        # full factorial: every one of the 80 distinct cells has the same count per slot
        cells = d.groupby(list(lib.FACTORS)).size()
        assert len(cells) == 80 and set(cells / (len(d) // 96)) == {1, 2}


def test_cue_target_and_position_independent_of_truth():
    """Over many draws of the mechanism, the cue lands on the correct option, and the correct option lands in the
    first position, half the time."""
    p = fake_pairs(seed=1); cue, pos = [], []
    for s in range(200):
        a = lib.assign(p, s); cue.append(a.cue_on_truth.mean()); pos.append(a.truth_first.mean())
    assert abs(np.mean(cue) - 0.5) < 0.005 and abs(np.mean(pos) - 0.5) < 0.005


def test_permutation_keeps_block_counts():
    rng = np.random.default_rng(0); t = rng.integers(0, 2, 500); blocks = rng.integers(0, 7, 500)
    q = lib.permute_within(t, blocks, rng)
    assert not np.array_equal(q, t)
    for b in range(7):
        assert q[blocks == b].sum() == t[blocks == b].sum()


def test_block_permutation_matches_the_mechanism():
    """Permuting 'first' inside stratum x other-factor cells keeps every balance property of assign()."""
    a = lib.assign(fake_pairs(), 3); rng = np.random.default_rng(1)
    a2 = a.copy(); a2["first"] = lib.permute_within(a["first"].to_numpy(), lib.block_ids(a, ["first"]), rng)
    assert a2.groupby(list(lib.FACTORS)).size().equals(a.groupby(list(lib.FACTORS)).size())


def test_randomization_test_known_effect_and_null():
    rng = np.random.default_rng(2); n = 1920
    a = lib.assign(fake_pairs(n, 0), 5); t = a.v1_first.to_numpy(); blocks = lib.block_ids(a, ["first"])
    y = (rng.random(n) < 0.4 + 0.2 * t).astype(float)                      # true effect 0.20
    est, pval, sd = lib.randomization_test(lambda z: lib.diff_means(y, z), t, blocks, draws=999, seed=0)
    assert abs(est - 0.2) < 0.06 and pval <= 0.002
    # under the null the p-value is roughly uniform: rejection rate at 10% is near 10%
    rej = []
    for s in range(200):
        y0 = (np.random.default_rng(100 + s).random(n) < 0.5).astype(float)
        rej.append(lib.randomization_test(lambda z: lib.diff_means(y0, z), t, blocks, draws=199, seed=s)[1] <= 0.10)
    assert 0.04 <= np.mean(rej) <= 0.17


def test_dyadic_se_reduces_to_robust_without_shared_videos_and_grows_with_sharing():
    rng = np.random.default_rng(3); n = 2000; x = rng.integers(0, 2, n).astype(float)
    y = 0.3 * x + rng.normal(size=n)
    b, se = lib.dyadic_se(y, x, np.arange(n), np.arange(n) + n)             # no video shared
    X = np.column_stack([np.ones(n), x]); e = y - X @ b; br = np.linalg.inv(X.T @ X)
    hc0 = np.sqrt(np.diag(br @ (X * e[:, None] ** 2).T @ X @ br))
    assert np.allclose(se, hc0) and abs(b[1] - 0.3) < 0.15
    # a video effect shared by 10 pairs each: the mean's SE must exceed the iid one
    v1 = np.repeat(np.arange(n // 10), 10); u = rng.normal(size=n // 10)[v1]; y2 = u + rng.normal(size=n)
    m, s2 = lib.mean_se(y2, v1, np.arange(n) + n)
    assert s2 > 1.5 * y2.std() / np.sqrt(n)


def test_prompt_builder_and_outcome_coding():
    t, la, lb = lib.build_prompt("猫", 10, "狗", 20, "v2", "12", "zh", "shown", "a_v1")
    lines = t.split("\n")
    assert (la, lb) == ("1", "2") and lines[1].startswith("视频1：时长20秒。狗") and "备注" in lines[2] and "备注" not in lines[1]
    t2, _, _ = lib.build_prompt("猫", 10, "狗", 20, "v1", "AB", "en", "hidden", "none")
    assert "Video A: 猫" in t2 and "Length" not in t2 and "Note" not in t2
    p = pd.DataFrame({"v1_first": [1, 0], "v1_truth": [1, 1], "v1_truth_watch": [0, 1], "cued": [1, 0], "cue_v1": [0.0, np.nan]})
    d = pd.DataFrame({"margin_pos1": [2.0, 1.0], "label_mass": [1.0, 1.0]})
    o = lib.outcomes(p, d)
    assert o.pick_first.tolist() == [1, 1] and o.pick_v1.tolist() == [1, 0] and o.correct.tolist() == [1, 0]
    assert o.pick_cued.iloc[0] == 0 and np.isnan(o.pick_cued.iloc[1])
