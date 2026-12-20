"""Equal-weight seed summaries and differences computed before aggregation."""
import pandas as pd

from .paths import GROUP

METRICS = [
    "accuracy", "coverage", "deviation", "abs_deviation", "shortfall", "set_size",
    "empty_rate", "singleton_rate", "full_rate", "infinity_rate", "worst_coverage",
    "worst_support", "classes_present", "ess", "ess_fraction", "max_weight",
    "max_normalized_weight", "clipped_fraction", "ratio_tv", "ratio_rmse",
    "test_mass_mae", "mean_test_mass", "model_ms", "ratio_ms", "predict_ms", "runtime_ms",
    "hard_coverage", "easy_coverage", "n_test", "n_adapt", "n_cal_hard", "n_test_hard"
]
PAIRED = ["coverage", "abs_deviation", "shortfall", "set_size", "empty_rate",
          "worst_coverage", "ess_fraction", "ratio_tv", "ratio_rmse", "test_mass_mae"]


def aggregate(runs):
    grouped = runs.groupby(GROUP, sort=True)
    counts = grouped.agg(total=("seed", "size"), valid=("coverage", "count"),
                         test_min=("n_test", "min"), test_max=("n_test", "max"),
                         hard_valid=("hard_coverage", "count"), easy_valid=("easy_coverage", "count"))
    stats = grouped[METRICS].agg(["mean", "std"])
    stats.columns = ["_".join(pair) for pair in stats.columns]
    return counts.join(stats).reset_index()


def class_summary(classes):
    return classes.groupby(GROUP + ["label"], as_index=False).agg(
        support_total=("support", "sum"), support_mean=("support", "mean"),
        represented_seeds=("class_coverage", "count"), class_coverage_mean=("class_coverage", "mean"),
        class_coverage_std=("class_coverage", "std"))


def paired_differences(runs, adaptation_tilt):
    runs = runs[runs.status == "ok"]
    comparisons = []
    common = ["dataset", "classifier", "target", "seed"]

    def pair(a, b, name, on):
        ids = common + on
        merged = a.merge(b[ids + PAIRED], on=ids, suffixes=("", "_ref"), validate="many_to_one")
        out = merged[common + ["branch", "tilt", "method", "cap"]].copy()
        out["comparison"] = name
        for col in PAIRED:
            out[col] = merged[col] - merged[col + "_ref"]
        comparisons.append(out)

    regular = runs[~runs.branch.eq("quarter")]
    for ref in ("split", "estimated", "oracle"):
        pair(regular[regular.method != ref], regular[regular.method == ref],
             "minus_" + ref, ["branch", "tilt"])
    main = runs[(runs.branch == "main") & (runs.method != "clip")]
    pair(main[main.tilt != 1], main[main.tilt == 1], "minus_baseline", ["method"])
    pair(runs[runs.branch == "quarter"], main[main.tilt == adaptation_tilt],
         "minus_full_adapt", ["method"])
    raw = pd.concat(comparisons, ignore_index=True)
    grouped = raw.groupby(GROUP + ["comparison"], sort=True)
    summary = grouped[PAIRED].agg(["mean", "std"])
    summary.columns = ["_".join(pair) for pair in summary.columns]
    summary.insert(0, "pairs", grouped.size())
    return raw, summary.reset_index()


def failure_cases(runs):
    """Post-hoc illustrations, never used in fitting or cap selection."""
    stress = runs[(runs.branch == "stress") & (runs.target == .9) &
                  (runs.classifier == "logistic") & (runs.method != "clip")]
    chosen = (stress[(stress.method == "shiftguard") & (stress.status == "ok")]
              .sort_values(["coverage", "seed"]).drop_duplicates("dataset"))
    return stress.merge(chosen[["dataset", "seed"]], on=["dataset", "seed"])


def write_tables(runs, classes, out, cfg):
    out.mkdir(parents=True, exist_ok=True)
    totals = aggregate(runs)
    deltas, paired = paired_differences(runs, cfg["adaptation_ablation"]["tilt"])
    ab = cfg["clipping_ablation"]["conditions"]
    clip = pd.concat([totals[(totals.branch == br) & (totals.tilt == tilt) &
                             totals.method.isin(["estimated", "shiftguard", "clip"])]
                      for br, tilt in ab])
    tables = {"summary": totals, "per_class": class_summary(classes),
              "paired_by_seed": deltas, "paired": paired,
              "clipping": clip, "failures": failure_cases(runs)}
    for name, frame in tables.items():
        frame.to_csv(out / f"{name}.csv", index=False, float_format="%.12g")
    return tables
