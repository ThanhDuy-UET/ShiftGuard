"""Logistic source/target domain odds and fixed clipping."""
from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression


@dataclass(frozen=True)
class DomainRatio:
    model: LogisticRegression
    log_prior_correction: float
    limit: float

    def __call__(self, features):
        if not len(features):
            return np.empty(0)
        log_ratio = self.model.decision_function(features) + self.log_prior_correction
        return np.exp(np.clip(log_ratio, -self.limit, self.limit))


def fit_ratio(source, target, params, log_limit=30):
    """No class balancing or resampling. Correct odds by n_source / n_target."""
    ns, nt = len(source), len(target)
    if min(ns, nt) == 0:
        raise ValueError("Both domains must be observed")
    X = np.vstack([source, target])
    d = np.repeat([0, 1], [ns, nt])
    model = LogisticRegression(class_weight=None, **params).fit(X, d)
    return DomainRatio(model, float(np.log(ns / nt)), log_limit)


def stabilize(cal, test, cap):
    if not np.isfinite(cap) or cap <= 0:
        raise ValueError("Cap must be positive and finite")
    return np.minimum(cal, cap), np.minimum(test, cap)
