"""Probabilistic classifiers. No fitting outside the proper training split."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def fit_predict(name, params, samples, seed):
    if name == "logistic":
        model = make_pipeline(StandardScaler(), LogisticRegression(random_state=seed, **params))
    elif name == "forest":
        model = RandomForestClassifier(random_state=seed, **params)
    else:
        raise ValueError(name)
    model.fit(samples.x["train"], samples.y_train)
    if not np.array_equal(model.classes_, np.arange(len(model.classes_))):
        raise ValueError("Unexpected class order")
    return {role: model.predict_proba(x) for role, x in samples.x.items() if role != "train"}


def margin(probs):
    top = np.partition(probs, -2, axis=1)[:, -2:]
    return top[:, 1] - top[:, 0]
