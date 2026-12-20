"""Unsmoothed split and weighted split conformal classification."""
from bisect import bisect_left
from fractions import Fraction
from itertools import accumulate
import math
import numpy as np


def scores(prob, labels):
    prob, labels = np.asarray(prob, float), np.asarray(labels)
    if prob.ndim != 2 or labels.shape != (len(prob),) or labels.dtype.kind not in "iu":
        raise ValueError("Expected a probability matrix and integer label vector")
    if np.any((labels < 0) | (labels >= prob.shape[1])):
        raise ValueError("Class outside the model vocabulary")
    return 1.0 - prob[np.arange(len(prob)), labels]


def _check(s, target):
    s = np.asarray(s, dtype=float)
    if s.ndim != 1 or not s.size or not np.isfinite(s).all() or not 0 < target < 1:
        raise ValueError("Need finite calibration scores and 0 < target < 1")
    return s


def split_quantile(s, target):
    s = _check(s, target)
    rank = math.ceil((len(s) + 1) * Fraction(str(target)))
    return np.partition(s, rank - 1)[rank - 1] if rank <= len(s) else np.inf


def weighted_quantiles(s, w, w_test, target):
    """Smallest q reaching target mass, including an atom w_test at +infinity.

    Do not normalize calibration and test weights separately. Allow zero weights
    only when the calibration total is positive. Return one q per test point.
    """
    s = _check(s, target)
    w, wt = np.asarray(w, float), np.atleast_1d(np.asarray(w_test, float))
    if w.shape != s.shape or wt.ndim != 1:
        raise ValueError("Weight shape mismatch")
    if not (np.isfinite(w).all() and np.isfinite(wt).all()
            and (w >= 0).all() and (wt >= 0).all() and w.max() > 0):
        raise ValueError("Invalid weights")
    order = np.argsort(s, kind="stable")
    # Finite binary floats have power-of-two denominators. Work in common
    # integer units so equality is distinct from a one-ulp excess, even if
    # summing the original weights in float64 would overflow.
    level = Fraction(str(target))
    pairs = [x.as_integer_ratio() for x in w[order].tolist() + wt.tolist()]
    scale = max(d for _, d in pairs)
    units = [num * (scale // den) for num, den in pairs]
    cumulative = list(accumulate(units[:len(s)]))
    scaled = [level.denominator * total for total in cumulative]
    index = np.fromiter(
        (bisect_left(scaled, level.numerator * (cumulative[-1] + u))
         for u in units[len(s):]), dtype=np.intp
    )
    return np.append(s[order], np.inf)[index]


def prediction_sets(prob, q):
    """Include ties. Empty and full sets are both legitimate outputs."""
    prob, q = np.asarray(prob, float), np.asarray(q, float)
    if prob.ndim != 2 or (q.ndim and q.shape != (len(prob),)) or np.isnan(q).any():
        raise ValueError("Expected a scalar threshold or one threshold per row")
    return (1.0 - prob) <= q.reshape(-1, 1)
