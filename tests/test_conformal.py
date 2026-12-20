import numpy as np
import pytest

from shiftguard.conformal import prediction_sets, scores, split_quantile, weighted_quantiles


def test_score_labels():
    p = np.array([[.3, .7], [.85, .15], [.4, .6]])
    np.testing.assert_allclose(scores(p, [1, 0, 0]), [.3, .15, .6])
    with pytest.raises(ValueError):
        scores(p, [1, -1, 2])


def test_split_rank_and_infinity():
    assert split_quantile([.4, .2, .1, .3], .6) == .3
    assert np.isinf(split_quantile([.1, .2, .3, .4], .9))
    assert split_quantile(np.arange(19), .95) == 18


def test_weighted_order_including_infinity_and_ties():
    # Ordered masses 5, 3, 1. At 90%, w*=1 reaches 9, w*>1 cannot.
    s, w = [.7, .2, .4], [1, 5, 3]
    np.testing.assert_array_equal(weighted_quantiles(s, w, [0, 1, 1.1], .9),
                                  [.7, .7, np.inf])
    np.testing.assert_array_equal(weighted_quantiles(s, w, [1, 2, 9], .5),
                                  [.2, .4, .7])
    assert weighted_quantiles([.3, .3, .8], [2, 3, 2], [1], .625)[0] == .3


@pytest.mark.parametrize("target", [.5, .9, .95])
def test_unit_weights_and_scale_invariance(target):
    rng = np.random.default_rng(12)
    for n in (3, 9, 19, 49, 95, 300):
        s = rng.random(n)
        q = weighted_quantiles(s, np.ones(n), np.ones(5), target)
        np.testing.assert_array_equal(q, np.full(5, split_quantile(s, target)))
        w, wt = rng.random(n), rng.random(5)
        expected = weighted_quantiles(s, w, wt, target)
        np.testing.assert_array_equal(expected, weighted_quantiles(s, 9.2*w, 9.2*wt, target))


def test_weighted_against_expanded_integer_measure():
    rng = np.random.default_rng(98)
    for _ in range(45):
        s = rng.random(15)
        w = rng.integers(1, 10, 15)
        for target in [.9, .95]:
            expected = []
            for test in [1, 3, 20]:
                atoms = np.sort(np.repeat(np.append(s, np.inf), np.append(w, test)))
                expected.append(atoms[int(np.ceil(target * len(atoms))) - 1])
            np.testing.assert_array_equal(weighted_quantiles(s, w, [1, 3, 20], target), expected)


@pytest.mark.parametrize("w", [[0, 0], [-1, 1], [2], [1, np.nan]])
def test_invalid_weights_rejected(w):
    with pytest.raises(ValueError):
        weighted_quantiles([.2, .3], w, [1], .9)


def test_prediction_sets_including_empty_full_and_ties():
    prob = np.array([[.5, .5], [.4, .6], [.8, .2], [.2, .8]])
    q = [.5, .1, .4, np.inf]
    np.testing.assert_array_equal(prediction_sets(prob, q),
                                  [[1, 1], [0, 0], [1, 0], [1, 1]])
    np.testing.assert_array_equal(prediction_sets(prob, .5)[0], [1, 1])


def test_oracle_coverage_exact_enumeration():
    # A two-point population where changing hard-case prevalence breaks Split.
    # For n=9 and target .9, count hard calibration cases instead of random draws.
    from math import comb
    n, target = 9, .9
    p, q = .1, .5
    weighted, ordinary = 0., 0.
    for h in range(n+1):
        mass = comb(n, h) * p**h * (1-p)**(n-h)
        s = np.repeat([.1, .9], [n-h, h])
        w = np.repeat([1., 9.], [n-h, h])
        candidates = np.array([.1, .9])
        thresholds = weighted_quantiles(s, w, [1., 9.], target)
        weighted += mass * np.dot([1-q, q], candidates <= thresholds)
        ordinary += mass * np.dot([1-q, q], candidates <= split_quantile(s, target))
    assert ordinary < target <= weighted
    assert ordinary == pytest.approx(1 - q*(1-p)**n)
