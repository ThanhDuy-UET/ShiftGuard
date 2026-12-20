"""Target selection depends on X and a fixed, independently fitted design only."""
from dataclasses import dataclass

import numpy as np
from scipy.special import expit

from .model import margin


@dataclass(frozen=True)
class Design:
    edges: np.ndarray
    center: float
    scale: float
    margins: dict
    proxy: dict
    features: dict


@dataclass(frozen=True)
class Condition:
    branch: str
    tilt: int
    hard: dict
    ratios: dict
    adapt: np.ndarray
    test: np.ndarray


def make_design(samples, probabilities, proxy_name, cfg):
    margins = {key: margin(probs) for key, probs in probabilities.items()}
    edges = np.quantile(margins["design"], cfg["margin_quantiles"], method=cfg["quantile_method"])
    if proxy_name == "negative_mean_ink":
        raw = {key: -samples.x[key].mean(axis=1) for key in margins}
    elif proxy_name == "mean_radius":
        raw = {key: samples.x[key][:, 0] for key in margins}
    else:
        raise ValueError(proxy_name)
    q1, center, q3 = np.quantile(raw["design"], [0.25, 0.5, 0.75])
    scale = float(q3 - q1) or 1.0
    proxy = {key: (v - center) / scale for key, v in raw.items()}
    features = {}
    for key, m in margins.items():
        cells = np.searchsorted(edges, m, side="left")
        indicators = np.eye(len(edges) + 1)[cells]
        # The domain model never receives the branch, tilt or true acceptance.
        features[key] = np.column_stack([indicators, proxy[key]])
    return Design(edges, float(center), scale, margins, proxy, features)


def conditions(design, samples, cfg):
    """Use common independent uniform streams across paired scenarios."""
    for branch in ("main", "stress", "selection"):
        spec = cfg[branch]
        for b in spec.get("tilts", [0]):  # code 0 designates smooth selection, not a tilt
            if branch == "selection":
                eps = spec["acceptance_floor"]
                hard = {k: z >= spec["offset"] for k, z in design.proxy.items()}
                ratios = {k: eps + (1 - eps) * expit(spec["slope"] * (z - spec["offset"]))
                          for k, z in design.proxy.items()}
                bound = 1.0
            else:
                tau = design.edges[cfg["margin_quantiles"].index(spec["hard_quantile"])]
                hard = {k: m <= tau for k, m in design.margins.items()}
                ratios = {k: np.where(mask, float(b), 1.0) for k, mask in hard.items()}
                bound = b
            adapt = np.flatnonzero(samples.u_adapt <= ratios["adapt_pool"] / bound)
            test = np.flatnonzero(samples.u_test <= ratios["test_pool"] / bound)
            yield Condition(branch, b, hard, ratios, adapt, test)
            ab = cfg["adaptation_ablation"]
            if branch == "main" and b == ab["tilt"]:
                ordered = samples.adapt_order[np.isin(samples.adapt_order, adapt)]
                n = max(1, int(ab["fraction"] * len(adapt)))
                yield Condition("quarter", b, hard, ratios, np.sort(ordered[:n]), test)


def variants(cfg, branch, tilt):
    methods = cfg["adaptation_ablation"]["methods"] if branch == "quarter" else cfg["methods"]
    for method in methods:
        yield method, cfg["weight_cap"] if method == "shiftguard" else None
    ab = cfg["clipping_ablation"]
    if [branch, tilt] in ab["conditions"]:
        for cap in ab["extra_caps"]:
            yield "clip", cap
