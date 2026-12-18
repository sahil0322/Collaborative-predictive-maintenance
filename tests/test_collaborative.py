import numpy as np
from src.similarity.site_similarity import distance_matrix, standardise, median_sigma
from src.models.collaborative import softmax_weights, uniform_weights, alpha_from_size, combine


def _rand(K=6, d=10, seed=0):
    return np.random.default_rng(seed).normal(size=(K, d))


def test_distance_symmetric_zero_diagonal():
    D = distance_matrix(standardise(_rand()))
    assert np.allclose(D, D.T) and np.allclose(np.diag(D), 0) and (D >= 0).all()


def test_weights_nonnegative_sum_to_one_and_exclude_self():
    D = distance_matrix(standardise(_rand()))
    W = softmax_weights(D, median_sigma(D))
    assert (W >= 0).all() and np.allclose(W.sum(1), 1) and np.allclose(np.diag(W), 0)
    assert np.allclose(uniform_weights(6).sum(1), 1)


def test_closer_sites_get_more_weight():
    D = distance_matrix(standardise(_rand()))
    W = softmax_weights(D, median_sigma(D))
    for s in range(len(D)):
        others = [k for k in range(len(D)) if k != s]
        assert np.argmin(D[s, others]) == np.argmax(W[s, others])


def test_alpha_bounds_and_monotone():
    a = alpha_from_size([2, 5, 10, 40], 10)
    assert ((a > 0) & (a < 1)).all() and (np.diff(a) > 0).all()


def test_alpha_one_equals_local_and_own_model_excluded_from_shared_sum():
    rng = np.random.default_rng(1)
    P = rng.normal(size=(20, 6)); sites = rng.integers(0, 6, 20)
    W = softmax_weights(distance_matrix(standardise(_rand())), 1.0)
    assert np.allclose(combine(P, sites, W, 1.0), P[np.arange(20), sites])
    # changing the own-site column changes the output only through alpha*own, never through the shared sum
    P2 = P.copy(); P2[np.arange(20), sites] += 7.0
    assert np.allclose(combine(P2, sites, W, 0.0), combine(P, sites, W, 0.0))


def test_collaborative_really_uses_other_sites_models():
    rng = np.random.default_rng(2)
    P = rng.normal(size=(20, 6)); sites = rng.integers(0, 6, 20)
    W = softmax_weights(distance_matrix(standardise(_rand())), 1.0)
    base = combine(P, sites, W, 0.5)
    P2 = P.copy()
    for i in range(20):
        k = (sites[i] + 1) % 6
        P2[i, k] += 5.0
    assert not np.allclose(combine(P2, sites, W, 0.5), base)


def test_identical_sites_give_global_like_uniform_average():
    D = np.zeros((5, 5))
    W = softmax_weights(D, median_sigma(D))
    assert np.allclose(W, uniform_weights(5))
    P = np.random.default_rng(3).normal(size=(10, 5)); sites = np.arange(10) % 5
    out = combine(P, sites, W, 0.0)
    expect = np.array([(P[i].sum() - P[i, sites[i]]) / 4 for i in range(10)])
    assert np.allclose(out, expect)
