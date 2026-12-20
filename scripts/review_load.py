"""Supplementary review rates for Digits, by method, in percentage points."""
from pathlib import Path

import pandas as pd


def main():
    runs = pd.read_csv(Path(__file__).resolve().parents[1] / "results/raw/runs.csv")
    methods = ["split", "oracle", "estimated", "shiftguard"]
    subset = runs.query(
        "dataset == 'digits' and classifier == 'logistic' and branch == 'main' "
        "and tilt == 8 and target == 0.90 and method in @methods"
    ).copy()
    if len(subset) != 40 or subset.groupby("method").seed.nunique().reindex(methods).ne(10).any():
        raise ValueError("Expected one observation for each of four methods and ten seeds")
    subset["review"] = 1 - subset.singleton_rate
    subset["multi"] = subset.review - subset.empty_rate
    summary = subset.groupby("method").agg(
        empty=("empty_rate", "mean"), multi=("multi", "mean"),
        review=("review", "mean"), review_sd=("review", "std"),
        coverage=("coverage", "mean"),
    )
    print((100 * summary.loc[methods]).to_string(float_format="{:.2f}".format))


if __name__ == "__main__":
    main()
