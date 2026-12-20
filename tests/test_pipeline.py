from dataclasses import replace

import numpy as np
from threadpoolctl import threadpool_limits

from shiftguard import data
from shiftguard.experiment import build_predictions, run_split
from shiftguard.model import fit_predict
from shiftguard.paths import read_config
from shiftguard.shift import conditions, make_design


def small_config():
    cfg = read_config()
    cfg["classifiers"]["forest"]["n_estimators"] = 5
    return cfg


def test_roles_and_shared_shift_streams():
    cfg = small_config()
    samples = data.prepare("digits", 23, cfg)
    ids = np.concatenate(list(samples.ids.values()))
    np.testing.assert_array_equal(np.sort(ids), np.arange(1797))
    with threadpool_limits(1):
        probs = fit_predict("logistic", cfg["classifiers"]["logistic"], samples, 23)
    design = make_design(samples, probs, "negative_mean_ink", cfg)
    all_cases = {(s.branch, s.tilt): s for s in conditions(design, samples, cfg)}
    main = all_cases["main", 8]
    quarter = all_cases["quarter", 8]
    assert len(all_cases["main", 1].test) == len(samples.u_test)
    np.testing.assert_array_equal(main.test, quarter.test)
    assert set(quarter.adapt) <= set(main.adapt)
    assert set(main.test) <= set(all_cases["main", 4].test)
    assert set(np.unique(main.ratios["test_pool"])) <= {1, 8}
    smooth = all_cases["selection", 0].ratios["test_pool"]
    assert np.all((smooth >= cfg["selection"]["acceptance_floor"]) & (smooth <= 1))
    assert np.array_equal(np.flatnonzero(samples.u_test <= smooth), all_cases["selection", 0].test)


def test_permuting_heldout_labels_cannot_change_predictions(monkeypatch):
    cfg = small_config()
    dataset, seed = "breast_cancer", 37
    original = data.prepare(dataset, seed, cfg)
    X, y = data.LOADERS[dataset](return_X_y=True)
    for role in ["test_pool", "adapt_pool", "design", "source_ref"]:
        ids = original.ids[role]
        y[ids] = y[ids[::-1]]
    monkeypatch.setitem(data.LOADERS, dataset, lambda return_X_y: (X, y))
    changed = data.prepare(dataset, seed, cfg)
    assert not hasattr(changed, "y_test")
    with threadpool_limits(1):
        a, wa, ma = build_predictions(dataset, seed, cfg, original)
        b, wb, mb = build_predictions(dataset, seed, cfg, changed)
    assert ma == mb
    for first, second in zip(wa, wb, strict=True):
        assert first.equals(second)
    for first, second in zip(a, b, strict=True):
        np.testing.assert_array_equal(first.sets, second.sets)
        np.testing.assert_array_equal(first.thresholds, second.thresholds)
        if first.sets is not None:
            assert not first.sets.flags.writeable


def test_empty_adaptation_does_not_drop_oracle_or_retry():
    cfg = small_config()
    s = data.prepare("breast_cancer", 11, cfg)
    s = replace(s, u_adapt=np.full_like(s.u_adapt, 2.0))  # force an empty pool
    with threadpool_limits(1):
        predictions, _, _ = build_predictions("breast_cancer", 11, cfg, s)
    for p in predictions:
        if p.row["branch"] == "main" and p.row["tilt"] == 1:
            available = p.row["method"] in {"oracle", "split"}
            assert p.row["status"] == ("ok" if available else "empty_adaptation")


def test_test_labels_only_loaded_after_every_prediction(monkeypatch):
    import shiftguard.experiment as experiment
    cfg = small_config()
    frozen = []
    original_build = experiment.build_predictions
    original_eval = data.evaluation_labels

    def build(*args):
        result = original_build(*args)
        frozen.extend(result[0])
        return result

    def labels(*args):
        assert len(frozen) == 144
        assert all(not p.sets.flags.writeable for p in frozen if p.sets is not None)
        return original_eval(*args)

    monkeypatch.setattr(experiment, "build_predictions", build)
    monkeypatch.setattr(data, "evaluation_labels", labels)
    with threadpool_limits(1):
        rows, _, _, _ = run_split("breast_cancer", 23, cfg)
    assert len(rows) == len(frozen) == 144
