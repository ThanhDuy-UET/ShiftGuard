import numpy as np
import pytest

from shiftguard.metrics import ess, evaluate, weight_metrics
from shiftguard.ratios import fit_ratio, stabilize

PARAMS = {"C": 10000, "tol": 1e-11, "max_iter": 500}


def test_domain_prior_correction_for_unequal_sample_sizes():
    ratio = fit_ratio(np.zeros((80, 1)), np.zeros((20, 1)), PARAMS)
    np.testing.assert_allclose(ratio(np.zeros((4, 1))), 1.0, atol=1e-6)
    assert ratio.log_prior_correction == pytest.approx(np.log(4))


def test_domain_ratio_matches_known_two_cell_odds():
    source = np.repeat([[0.], [1.]], [80, 20], axis=0)
    target = np.repeat([[0.], [1.]], [10, 40], axis=0)
    ratio = fit_ratio(source, target, PARAMS)
    np.testing.assert_allclose(ratio(np.array([[0.], [1.]])), [.25, 4.], rtol=1e-4)
    with pytest.raises(ValueError):
        fit_ratio(source, target[:0], PARAMS)


def test_stabilization_applies_to_both_sides():
    cal, test = np.array([.1, 9.]), np.array([7., 1.])
    a, b = stabilize(cal, test, 2.)
    np.testing.assert_array_equal(a, [.1, 2])
    np.testing.assert_array_equal(b, [2, 1])
    assert cal.max() == 9 and test.max() == 7


def test_ess_and_error_are_scale_invariant():
    assert ess(np.ones(8)) == 8
    assert ess([1, 3]) == pytest.approx(1.6)
    ref = np.array([1., 3.])
    diagnostics = weight_metrics(5*ref, 5*ref, ref, ref)
    for name in ("ratio_tv", "ratio_rmse", "test_mass_mae"):
        assert diagnostics[name] == pytest.approx(0)
    assert weight_metrics(np.ones(2), ref, ref, ref)["ratio_tv"] == pytest.approx(.25)


def test_metrics_missing_classes_and_empty_sets():
    labels = np.array([0, 1, 0, 1])
    point = np.array([0, 0, 0, 1])
    sets = np.array([[1,0,0], [0,0,0], [1,1,1], [0,1,0]], bool)
    row, levels = evaluate(labels, point, sets, np.array([.3,.1,np.inf,.2]),
                           np.array([1,1,0,0], bool), .9)
    assert row["accuracy"] == row["coverage"] == .75
    assert row["deviation"] == pytest.approx(-.15)
    assert row["set_size"] == 1.25
    assert row["worst_coverage"] == row["hard_coverage"] == .5
    assert row["full_rate"] == row["empty_rate"] == row["infinity_rate"] == .25
    assert row["worst_support"] == 2
    assert np.isnan(levels[2]["class_coverage"]) and levels[2]["support"] == 0
