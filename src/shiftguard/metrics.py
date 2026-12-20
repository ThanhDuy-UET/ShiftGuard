"""Metrics on frozen prediction sets. No estimators are fitted in this module."""
import numpy as np


def ess(weights):
    w = np.asarray(weights, float)
    if w.ndim != 1 or not np.isfinite(w).all() or (w < 0).any() or not w.sum():
        raise ValueError("Invalid ESS weights")
    return float(w.sum() ** 2 / (w @ w))


def weight_metrics(w, wt, oracle, oracle_test):
    norm, ref = w / w.mean(), oracle / oracle.mean()
    diff = norm - ref
    mass = wt / (w.sum() + wt)
    true_mass = oracle_test / (oracle.sum() + oracle_test)
    size = ess(w)
    return dict(ess=size, ess_fraction=size / len(w), max_weight=w.max(),
                max_normalized_weight=norm.max(), ratio_tv=np.abs(diff).mean() / 2,
                ratio_rmse=np.sqrt(np.mean(diff ** 2)),
                test_mass_mae=np.mean(np.abs(mass - true_mass)) if mass.size else np.nan,
                mean_test_mass=mass.mean() if mass.size else np.nan)


def evaluate(labels, point, sets, q, group, target):
    """Worst class is the minimum over represented classes, with support reported."""
    n, k = sets.shape
    if n == 0 or len(labels) != n:
        raise ValueError("Provide a nonempty matched test sample")
    hit = sets[np.arange(n), labels]
    sizes = sets.sum(axis=1)
    counts = np.bincount(labels, minlength=k)
    covered = np.bincount(labels[hit], minlength=k)
    cc = np.divide(covered, counts, out=np.full(k, np.nan), where=counts > 0)
    worst = int(np.nanargmin(cc))
    coverage = hit.mean()
    gap = coverage - target
    metrics = dict(accuracy=np.mean(point == labels), coverage=coverage, deviation=gap,
                   abs_deviation=abs(gap), shortfall=max(0.0, -gap), set_size=sizes.mean(),
                   empty_rate=np.mean(sizes == 0), singleton_rate=np.mean(sizes == 1),
                   full_rate=np.mean(sizes == k), infinity_rate=np.isposinf(q).mean(),
                   worst_class=worst, worst_coverage=cc[worst], worst_support=counts[worst],
                   classes_present=np.count_nonzero(counts), n_covered=int(hit.sum()),
                   hard_coverage=hit[group].mean() if group.any() else np.nan,
                   easy_coverage=hit[~group].mean() if (~group).any() else np.nan)
    per_class = [dict(label=i, support=counts[i], covered=covered[i], class_coverage=cc[i])
                 for i in range(k)]
    return metrics, per_class
