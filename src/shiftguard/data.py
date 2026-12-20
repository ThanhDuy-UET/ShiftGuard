"""Source dataset and disjoint roles. Only train/calibration labels leave prepare()."""
from dataclasses import dataclass
from hashlib import sha256

import numpy as np
from sklearn.datasets import load_breast_cancer, load_digits

LOADERS = {"digits": load_digits, "breast_cancer": load_breast_cancer}
ROLES = ("train", "design", "source_ref", "calibration", "adapt_pool", "test_pool")


@dataclass(frozen=True)
class Samples:
    ids: dict[str, np.ndarray]
    x: dict[str, np.ndarray]
    y_train: np.ndarray
    y_cal: np.ndarray
    u_adapt: np.ndarray
    u_test: np.ndarray
    adapt_order: np.ndarray
    fingerprint: str


def split_ids(n, sizes, rng):
    if len(sizes) != len(ROLES) or sum(sizes) != n or min(sizes) <= 0:
        raise ValueError("Six positive role sizes must partition the dataset")
    parts = np.split(rng.permutation(n), np.cumsum(sizes)[:-1])
    if not np.array_equal(np.sort(np.concatenate(parts)), np.arange(n)):
        raise AssertionError("Roles must be disjoint and exhaustive")
    return dict(zip(ROLES, parts, strict=True))


def prepare(dataset, seed, cfg):
    spec = cfg["datasets"][dataset]
    if tuple(cfg["role_order"]) != ROLES:
        raise ValueError("Unknown role order")
    X, y = LOADERS[dataset](return_X_y=True)
    if not np.isfinite(X).all():
        raise ValueError("Non-finite features")
    streams = np.random.SeedSequence([seed, spec["code"]]).spawn(4)
    perm, adapt, test, sub = map(np.random.default_rng, streams)
    ids = split_ids(len(X), spec["sizes"], perm)
    x = {key: X[idx] for key, idx in ids.items()}
    # Never retain a parent label array or a view onto it.
    y_train = y[ids["train"]].copy()
    y_cal = y[ids["calibration"]].copy()
    if not np.array_equal(np.unique(y_train), np.arange(spec["classes"])):
        raise ValueError(f"Missing training class in {dataset}, seed {seed}")
    return Samples(ids, x, y_train, y_cal, adapt.random(len(x["adapt_pool"])),
                   test.random(len(x["test_pool"])), sub.permutation(len(x["adapt_pool"])),
                   sha256(X.astype("<f8").tobytes()).hexdigest())


def evaluation_labels(dataset, indices):
    """The evaluator calls this only after every mask for the split is frozen."""
    return LOADERS[dataset](return_X_y=True)[1][indices].copy()
