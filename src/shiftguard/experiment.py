"""Fit, predict, freeze, and only then evaluate each dataset/seed."""
from dataclasses import dataclass
from hashlib import sha256
from time import perf_counter

import numpy as np
import pandas as pd

from . import data
from .conformal import prediction_sets, scores, split_quantile, weighted_quantiles
from .metrics import evaluate, weight_metrics
from .model import fit_predict
from .paths import KEYS
from .ratios import fit_ratio, stabilize
from .shift import conditions, make_design, variants


def elapsed_ms(start):
    return 1000 * (perf_counter() - start)


@dataclass(frozen=True)
class Prediction:
    row: dict
    test: np.ndarray
    hard: np.ndarray
    point: np.ndarray
    sets: np.ndarray | None
    thresholds: np.ndarray | None


def _estimate(features, condition, cfg):
    if not len(condition.adapt):
        return None, 0.0
    start = perf_counter()
    ratio = fit_ratio(features["source_ref"], features["adapt_pool"][condition.adapt],
                      cfg["domain"], cfg["numerical_log_limit"])
    weights = ratio(features["calibration"]), ratio(features["test_pool"][condition.test])
    return weights, elapsed_ms(start)


def _weights(method, cap, estimated, oracle):
    if method == "split":
        return tuple(np.ones_like(x) for x in oracle)
    if method == "oracle":
        return oracle
    if estimated is None:
        return None
    return stabilize(*estimated, cap) if cap is not None else estimated


def _make_sets(method, cal_scores, probs, weights, target):
    if method == "split":
        q = np.full(len(probs), split_quantile(cal_scores, target))
    else:
        q = weighted_quantiles(cal_scores, *weights, target)
    sets = prediction_sets(probs, q)
    q.flags.writeable = False
    sets.flags.writeable = False
    return sets, q


def _cell_counts(x):
    return x[:, :-1].sum(axis=0).astype(int).tolist()


def build_predictions(dataset, seed, cfg, samples):
    """No test, adaptation, design or source-reference labels in this interface."""
    models, model_times, cal_scores = {}, {}, {}
    for name, params in cfg["classifiers"].items():
        start = perf_counter()
        models[name] = fit_predict(name, params, samples, seed)
        cal_scores[name] = scores(models[name]["calibration"], samples.y_cal)
        model_times[name] = elapsed_ms(start)

    design = make_design(samples, models[cfg["shift_classifier"]],
                         cfg["datasets"][dataset]["proxy"], cfg)
    audit = dict(dataset=dataset, seed=seed, feature_sha256=samples.fingerprint,
                 ids={k: v.tolist() for k, v in samples.ids.items()},
                 margin_edges=design.edges.tolist(), proxy_center=float(design.center),
                 proxy_scale=design.scale, conditions=[])
    predictions, weight_frames = [], []
    for condition in conditions(design, samples, cfg):
        branch, b, idx = condition.branch, condition.tilt, condition.test
        cal_oracle = condition.ratios["calibration"]
        oracle = cal_oracle, condition.ratios["test_pool"][idx]
        hard = condition.hard["test_pool"][idx]
        estimated, ratio_ms = _estimate(design.features, condition, cfg)
        base = dict(dataset=dataset, seed=seed, branch=branch, tilt=b)
        audit["conditions"].append(dict(
            branch=branch, tilt=b, test_ids=samples.ids["test_pool"][idx].tolist(),
            adapt_ids=samples.ids["adapt_pool"][condition.adapt].tolist(),
            source_counts=_cell_counts(design.features["source_ref"]),
            adapt_counts=_cell_counts(design.features["adapt_pool"][condition.adapt])))
        # One row per calibration feature, no outcomes. Oracle values are proportional.
        weight_frames.append(pd.DataFrame({
            **base, "id": samples.ids["calibration"], "oracle": cal_oracle,
            "estimated": estimated[0] if estimated else np.nan,
            "shiftguard": np.minimum(estimated[0], cfg["weight_cap"]) if estimated else np.nan
        }))
        info = dict(**base, n_train=len(samples.y_train), n_cal=len(cal_oracle),
                    n_design=len(samples.x["design"]), n_reference=len(samples.x["source_ref"]),
                    n_adapt_pool=len(samples.u_adapt), n_test_pool=len(samples.u_test),
                    n_adapt=len(condition.adapt), n_test=len(idx), n_test_hard=int(hard.sum()),
                    n_cal_hard=int(condition.hard["calibration"].sum()))

        for classifier, probabilities in models.items():
            probs = probabilities["test_pool"][idx]
            point = probs.argmax(axis=1)
            for target in cfg["targets"]:
                for method, cap in variants(cfg, branch, b):
                    uses_ratio = method in {"estimated", "shiftguard", "clip"}
                    row = dict(**info, classifier=classifier, target=target, method=method,
                               cap=cap or 0, model_ms=model_times[classifier],
                               ratio_ms=ratio_ms if uses_ratio else 0.0)
                    t0 = perf_counter()
                    weights = _weights(method, cap, estimated, oracle)
                    if not len(idx) or weights is None:
                        row["status"] = "empty_test" if not len(idx) else "empty_adaptation"
                        predictions.append(Prediction(row, idx, hard, point, None, None))
                        continue
                    sets, q = _make_sets(method, cal_scores[classifier], probs, weights, target)
                    row["predict_ms"] = elapsed_ms(t0)
                    row["runtime_ms"] = row["predict_ms"] + row["ratio_ms"]
                    row["mask_sha256"] = sha256(sets.tobytes()).hexdigest()
                    row.update(status="ok", **weight_metrics(*weights, *oracle))
                    row["clipped_fraction"] = (np.mean(estimated[0] > cap) if cap else 0.0)
                    predictions.append(Prediction(row, idx, hard, point, sets, q))
    return predictions, weight_frames, audit


def evaluate_predictions(predictions, test_labels, keys):
    rows, classes = [], []
    for p in predictions:
        row = dict(p.row)
        if p.sets is not None:
            if p.sets.flags.writeable:
                raise ValueError("Expected frozen test predictions")
            summary, levels = evaluate(test_labels[p.test], p.point, p.sets, p.thresholds,
                                       p.hard, row["target"])
            row.update(summary)
            key = {name: row[name] for name in keys}
            classes.extend({**key, **level} for level in levels)
        rows.append(row)
    return rows, classes


def run_split(dataset, seed, cfg):
    samples = data.prepare(dataset, seed, cfg)
    predictions, weights, audit = build_predictions(dataset, seed, cfg, samples)
    labels = data.evaluation_labels(dataset, samples.ids["test_pool"])
    rows, classes = evaluate_predictions(predictions, labels, KEYS)
    return rows, classes, weights, audit
