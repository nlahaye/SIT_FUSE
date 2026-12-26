import numpy as np

from sit_fuse.weak.diversity import calls, kappa, teacher_diversity


def test_identical_teachers_agree_and_count_once():
    rng = np.random.default_rng(0)
    truth = (rng.random(200) < 0.2).astype(float)
    n = np.full(200, 100.0)
    noise = rng.normal(0, 0.05, 200)
    t = {"a": (np.clip(truth + noise, 0, 1), n), "b": (np.clip(truth + noise, 0, 1), n)}
    anchor = (np.clip(truth + rng.normal(0, 0.05, 200), 0, 1), n)
    pairs, s = teacher_diversity(t, anchor)
    assert pairs.kappa.iloc[0] > 0.95 and s["mixed"] == 0.0
    assert pairs.error_corr.iloc[0] > 0.3 and s["effective_teachers"] < 1.6     # shared errors: ~ one teacher


def test_independent_errors_and_contradictions():
    rng = np.random.default_rng(1)
    truth = (rng.random(400) < 0.3).astype(float)
    n = np.full(400, 100.0)
    a = np.clip(truth + rng.normal(0, 0.2, 400), 0, 1)
    b = np.clip(truth + rng.normal(0, 0.2, 400), 0, 1)
    b[:40] = 1 - truth[:40]                                    # b contradicts on 10 % of the clusters
    pairs, s = teacher_diversity({"a": (a, n), "b": (b, n)}, (truth, n))
    assert 0.05 < s["mixed"] < 0.4 and abs(pairs.error_corr.iloc[0]) < 0.3 and s["effective_teachers"] > 1.5
    _, s2 = teacher_diversity({"a": (a, n), "b": (b, n)})
    assert not s2["anchored"] and np.isnan(s2["max_error_corr"])


def test_calls_and_kappa():
    assert list(calls([0.9, 0.05, 0.3, np.nan])) == [1, 0, -1, -1]
    assert kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0 and np.isnan(kappa([], []))
