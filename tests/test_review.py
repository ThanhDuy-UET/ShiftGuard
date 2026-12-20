"""Boundary and sampling checks independent of the production quantile code."""
from dataclasses import replace

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from shiftguard.conformal import split_quantile, weighted_quantiles
from shiftguard.data import prepare
from shiftguard.experiment import build_predictions
from shiftguard.model import fit_predict
from shiftguard.paths import read_config
from shiftguard.shift import conditions, make_design


def test_split_decimal_rank_is_integer():
    # 100 * float(.07) rounds above 7.
    assert split_quantile(np.arange(99), .07) == 6


def test_atom_at_and_immediately_above_alpha():
    wt = [1., np.nextafter(1., 2.)]
    np.testing.assert_array_equal(
        weighted_quantiles(np.arange(9), np.ones(9), wt, .9), [8., np.inf]
    )


def test_finite_weights_with_overflowing_sum():
    q = weighted_quantiles([1., 2.], [1e308, 1e308], [1e308], .5)
    np.testing.assert_array_equal(q, [2.])


@pytest.mark.parametrize("name,proxy", [("digits", "negative_mean_ink"),
                                        ("breast_cancer", "mean_radius")])
def test_acceptance_matches_oracle_in_both_pools(name, proxy):
    cfg = read_config()
    with threadpool_limits(1):
        for seed in cfg["seeds"]:
            samples = prepare(name, seed, cfg)
            probs = fit_predict("logistic", cfg["classifiers"]["logistic"], samples, seed)
            design = make_design(samples, probs, proxy, cfg)
            ordered = {k: np.sort(p, axis=1) for k, p in probs.items()}
            margins = {k: p[:, -1] - p[:, -2] for k, p in ordered.items()}
            raw = {k: (-x.mean(1) if name == "digits" else x[:, 0])
                   for k, x in samples.x.items()}
            lo, center, hi = np.percentile(raw["design"], [25, 50, 75])
            for case in conditions(design, samples, cfg):
                if case.branch == "quarter":
                    continue  # nested adaptation sample, covered by test_pipeline
                for key in ("calibration", "adapt_pool", "test_pool"):
                    if case.branch == "selection":
                        z = (raw[key] - center) / (hi - lo or 1.)
                        acceptance = .08 + .92 / (1. + np.exp(2. * (1. - z)))
                        bound = 1
                    else:
                        q = .05 if case.branch == "stress" else .25
                        rank = int(np.ceil(q * len(margins["design"])))
                        cutoff = sorted(margins["design"])[rank - 1]
                        bound = case.tilt
                        acceptance = np.where(margins[key] <= cutoff, 1., 1. / bound)
                    np.testing.assert_allclose(case.ratios[key], acceptance * bound,
                                               rtol=1e-14, atol=0.)
                    if key != "calibration":
                        u, ids = ((samples.u_adapt, case.adapt) if key == "adapt_pool"
                                  else (samples.u_test, case.test))
                        np.testing.assert_array_equal(np.flatnonzero(u <= acceptance), ids)


def test_calibration_labels_do_not_fit_models_or_weights():
    cfg = read_config()
    cfg["classifiers"]["forest"]["n_estimators"] = 5
    s = prepare("breast_cancer", 37, cfg)
    changed = replace(s, y_cal=1 - s.y_cal)
    with threadpool_limits(1):
        a, wa, ma = build_predictions("breast_cancer", 37, cfg, s)
        b, wb, mb = build_predictions("breast_cancer", 37, cfg, changed)
    assert ma == mb
    assert all(x.equals(y) for x, y in zip(wa, wb, strict=True))
    assert any(not np.array_equal(x.thresholds, y.thresholds)
               for x, y in zip(a, b, strict=True))
