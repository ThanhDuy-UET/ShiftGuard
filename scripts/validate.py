"""Fail closed on missing experiment cells, inconsistent metrics or repeat differences."""
import argparse
import hashlib
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from shiftguard.paths import CONFIG, GROUP, KEYS, RESULTS, read_config
from shiftguard.data import prepare
from shiftguard.model import fit_predict
from shiftguard.ratios import fit_ratio
from shiftguard.shift import make_design, conditions


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def expected_keys(cfg):
    conditions = [(br, b) for br in ("main", "stress") for b in cfg[br]["tilts"]]
    conditions += [("selection", 0), ("quarter", cfg["adaptation_ablation"]["tilt"])]
    extra = cfg["clipping_ablation"]
    for dataset, model, seed, target in itertools.product(
            cfg["datasets"], cfg["classifiers"], cfg["seeds"], cfg["targets"]):
        for branch, b in conditions:
            methods = cfg["methods"] if branch != "quarter" else cfg["adaptation_ablation"]["methods"]
            for method in methods:
                cap = cfg["weight_cap"] if method == "shiftguard" else 0
                yield dataset, model, seed, branch, b, target, method, cap
            if [branch, b] in extra["conditions"]:
                for cap in extra["extra_caps"]:
                    yield dataset, model, seed, branch, b, target, "clip", cap


def check_splits(cfg, manifest, runs, weights):
    index = ["dataset", "seed", "branch", "tilt"]
    groups = runs.groupby(index)
    wgroups = weights.groupby(index)
    seen = set()
    for rec in manifest:
        spec = cfg["datasets"][rec["dataset"]]
        ids = rec["ids"]
        require([len(ids[key]) for key in cfg["role_order"]] == spec["sizes"], "Role size")
        require(sorted(itertools.chain.from_iterable(ids.values())) == list(range(sum(spec["sizes"]))),
                "Split overlap or missing IDs")
        main = {}
        for cond in rec["conditions"]:
            key = (rec["dataset"], rec["seed"], cond["branch"], cond["tilt"])
            require(key not in seen, "Duplicate split condition")
            seen.add(key)
            frame = groups.get_group(key)
            for side in ("test", "adapt"):
                kept = cond[side + "_ids"]
                require(len(set(kept)) == len(kept) and set(kept) <= set(ids[side + "_pool"]),
                        "Role contamination")
                require(frame["n_" + side].eq(len(kept)).all(), "Retained count")
            require(sum(cond["source_counts"]) == len(ids["source_ref"]), "Reference counts")
            require(sum(cond["adapt_counts"]) == len(cond["adapt_ids"]), "Adaptation counts")
            if cond["branch"] == "main":
                main[cond["tilt"]] = cond
            if cond["branch"] == "quarter":
                full = main[cond["tilt"]]
                require(cond["test_ids"] == full["test_ids"], "Ablation changed test sample")
                require(set(cond["adapt_ids"]) <= set(full["adapt_ids"]), "Ablation subset")
                expected = int(len(full["adapt_ids"]) * cfg["adaptation_ablation"]["fraction"])
                require(len(cond["adapt_ids"]) == (max(1, expected) if full["adapt_ids"] else 0),
                        "Ablation size")
            saved = wgroups.get_group(key)
            require(saved.id.tolist() == ids["calibration"], "Weights misaligned")
            est = saved.estimated.to_numpy()
            np.testing.assert_allclose(saved.shiftguard, np.minimum(est, cfg["weight_cap"]))
            oracle = saved.oracle.to_numpy()
            if cond["branch"] == "selection":
                require(((oracle >= cfg["selection"]["acceptance_floor"]) & (oracle <= 1)).all(),
                        "Invalid smooth acceptance")
            else:
                require(set(oracle) <= {1, cond["tilt"]}, "Invalid step ratio")
            for (method, cap), group in frame[frame.status == "ok"].groupby(["method", "cap"]):
                v = {"oracle": oracle, "split": np.ones_like(oracle)}.get(method, est)
                if cap:
                    v = np.minimum(v, cap)
                u = v / v.sum()
                ref = oracle / oracle.sum()
                np.testing.assert_allclose(group.ess, 1 / np.square(u).sum())
                np.testing.assert_allclose(group.ratio_tv, .5 * np.abs(u-ref).sum(), atol=1e-12)
                np.testing.assert_allclose(group.ratio_rmse, np.linalg.norm(u-ref)*np.sqrt(len(u)),
                                           atol=1e-12)
        for side in ("test", "adapt"):
            last = set(ids[side + "_pool"])
            for b, cond in sorted(main.items()):
                now = set(cond[side + "_ids"])
                require((now == last if b == 1 else now <= last), "Non-nested target samples")
                last = now
    require(seen == set(groups.groups) == set(wgroups.groups), "Manifest mismatch")


def check_metrics(runs, per_class, cfg):
    r = runs[runs.status == "ok"].copy()
    expected_cols = [x for x in r if x not in ("easy_coverage", "hard_coverage")]
    require(r[expected_cols].notna().all().all(), "Unexpected NA in valid run")
    for col in ("accuracy", "coverage", "empty_rate", "full_rate", "infinity_rate",
                "singleton_rate", "ratio_tv", "worst_coverage", "clipped_fraction"):
        require(r[col].between(0, 1).all(), "Invalid " + col)
    require((r.infinity_rate <= r.full_rate).all(), "Infinity must give a full set")
    require((r.runtime_ms >= 0).all(), "Negative time")
    require((r.ess >= 1-1e-9).all() and (r.ess <= r.n_cal+1e-9).all(), "Invalid ESS")
    np.testing.assert_allclose(r.runtime_ms, r.predict_ms+r.ratio_ms, atol=1e-9)
    np.testing.assert_allclose(r.coverage, r.n_covered/r.n_test)
    np.testing.assert_allclose(r.deviation, r.coverage-r.target, atol=1e-12)
    np.testing.assert_allclose(r.abs_deviation, r.deviation.abs())
    np.testing.assert_allclose(r.shortfall, (-r.deviation).clip(lower=0))
    require((r.hard_coverage.isna() == (r.n_test_hard == 0)).all(), "Hard-group NA")
    require((r.easy_coverage.isna() == (r.n_test_hard == r.n_test)).all(), "Complement NA")
    np.testing.assert_allclose(r.n_covered, r.n_test_hard*r.hard_coverage.fillna(0) +
                               (r.n_test-r.n_test_hard)*r.easy_coverage.fillna(0))
    require(not per_class.duplicated(KEYS + ["label"]).any(), "Duplicate class")
    require((per_class.class_coverage.isna() == (per_class.support == 0)).all(), "Missing class")
    np.testing.assert_allclose(per_class.class_coverage, per_class.covered / per_class.support,
                               equal_nan=True)
    counts = per_class.groupby(KEYS).agg(n=("support","sum"), hits=("covered","sum"),
                                         worst=("class_coverage","min"), k=("label","size"),
                                         present=("class_coverage","count"))
    check = r.set_index(KEYS).sort_index()
    require(counts.index.equals(check.index), "Per-class keys")
    np.testing.assert_array_equal(counts.n, check.n_test)
    np.testing.assert_array_equal(counts.hits, check.n_covered)
    np.testing.assert_array_equal(counts.present, check.classes_present)
    np.testing.assert_allclose(counts.worst, check.worst_coverage)
    require((r.set_size >= 0).all() and (check.set_size <= counts.k).all(), "Invalid set size")
    for dataset, spec in cfg["datasets"].items():
        require(counts.loc[dataset].k.eq(spec["classes"]).all(), "Missing label row")
    base = r[(r.branch == "main") & (r.tilt == 1) & r.method.isin(["oracle", "split"])]
    paired = ["dataset","classifier","seed","target"]
    require(base.groupby(paired).mask_sha256.nunique().eq(1).all(), "Baseline mask mismatch")
    require(r.groupby(["dataset","classifier","seed","branch","tilt"]).accuracy.nunique().eq(1).all(),
            "Point accuracy changed between methods")
    for col in ("set_size","coverage","infinity_rate","full_rate"):
        inc = r.sort_values("target").groupby([k for k in KEYS if k != "target"])[col].diff()
        require((inc.dropna() >= -1e-12).all(), "Nonmonotone " + col)


def check_rank_masks(cfg, runs):
    """Reconstruct every set by tail probabilities, without test outcomes or quantiles.

    Include a candidate iff [w(*) + sum w_i 1{S_i >= s(*)}] / (W + w(*))
    exceeds alpha. Use integer percentages for the exact decimal targets.
    """
    groups = runs[runs.status == "ok"].groupby(["dataset", "seed", "branch", "tilt"])
    checked = 0
    with threadpool_limits(limits=1):
        for dataset, spec in cfg["datasets"].items():
            for seed in cfg["seeds"]:
                samples = prepare(dataset, seed, cfg)
                predictions = {m: fit_predict(m, params, samples, seed)
                               for m, params in cfg["classifiers"].items()}
                design = make_design(samples, predictions[cfg["shift_classifier"]], spec["proxy"], cfg)
                for case in conditions(design, samples, cfg):
                    key = dataset, seed, case.branch, case.tilt
                    if key not in groups.groups:
                        continue
                    all_rows = groups.get_group(key)
                    cal = case.ratios["calibration"]
                    test = case.ratios["test_pool"][case.test]
                    base = {"oracle": (cal, test), "split": (np.ones_like(cal), np.ones_like(test))}
                    if len(case.adapt):
                        x = design.features
                        ratio = fit_ratio(x["source_ref"], x["adapt_pool"][case.adapt],
                                          cfg["domain"], cfg["numerical_log_limit"])
                        base["estimated"] = ratio(x["calibration"]), ratio(x["test_pool"][case.test])
                    for model, pred in predictions.items():
                        s = 1 - pred["calibration"][np.arange(len(cal)), samples.y_cal]
                        candidate = 1 - pred["test_pool"][case.test]
                        tail = (s >= candidate[:, :, None]).astype(float)
                        for row in all_rows[all_rows.classifier == model].itertuples():
                            w, wt = base["estimated" if row.cap else row.method]
                            if row.cap:
                                w, wt = np.minimum(w, row.cap), np.minimum(wt, row.cap)
                            level = round(100 * row.target)
                            require(level == 100 * row.target, "Require integer percentage targets")
                            bound = (100-level) * (w.sum() + wt)
                            mask = 100 * ((tail @ w) + wt[:, None]) > bound[:, None]
                            require(hashlib.sha256(mask.tobytes()).hexdigest() == row.mask_sha256,
                                    f"Tail probability mismatch at {key}, {model}, {row.method}, {level}")
                            np.testing.assert_allclose(row.infinity_rate, (100*wt > bound).mean())
                            checked += 1
    require(checked == runs.status.eq("ok").sum(), "Incomplete rank audit")
    return checked


def check_tables(runs, tables):
    s = pd.read_csv(tables / "summary.csv").set_index(GROUP).sort_index()
    grouped = runs.groupby(GROUP)
    require(s.index.equals(grouped.size().index), "Aggregate keys")
    np.testing.assert_array_equal(s.valid, grouped.coverage.count())
    for name in [c[:-5] for c in s if c.endswith("_mean")]:
        np.testing.assert_allclose(s[name+"_mean"], grouped[name].mean(), atol=1e-10)
        np.testing.assert_allclose(s[name+"_std"], grouped[name].std(), atol=1e-10)
    deltas = pd.read_csv(tables / "paired_by_seed.csv")
    agg = pd.read_csv(tables / "paired.csv").set_index(GROUP+["comparison"]).sort_index()
    pairs = deltas.groupby(GROUP+["comparison"])
    np.testing.assert_array_equal(agg.pairs, pairs.size())
    np.testing.assert_allclose(agg.abs_deviation_mean, pairs.abs_deviation.mean(), atol=1e-10)
    require((pd.read_csv(tables / "clipping.csv").groupby(
        ["dataset","classifier","target","branch"]).size()==7).all(), "Clipping levels")
    return len(s)


def check_figures(folder):
    stems = {"coverage_logistic", "coverage_forest", "set_size_logistic", "set_size_forest",
             "worst_class_logistic", "worst_class_forest", "ess", "ratio_error", "tradeoff",
             "weights", "clipping", "failures", "selection", "paired_deviation"}
    for stem in stems:
        pdf = (folder / (stem+".pdf")).read_bytes()
        require(pdf.startswith(b"%PDF-") and b"%%EOF" in pdf[-50:], "Invalid figure PDF")
        with Image.open(folder / (stem+".png")) as im:
            require(im.width >= 2900 and min(im.info["dpi"]) >= 299, "PNG resolution")
            im.verify()
    return len(stems)


def check_repeat(out, second):
    for name in ("runs.csv", "per_class.csv", "weights.csv"):
        def comparable(path):
            d = pd.read_csv(path / "raw" / name, float_precision="round_trip")
            return d[[c for c in d if not c.endswith("_ms")]]
        pd.testing.assert_frame_equal(comparable(out), comparable(second), check_exact=True)
    for name in ("raw/manifest.json", "configuration.json"):
        require(read_config(out / name) == read_config(second / name), "Repeat mismatch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--repeat", type=Path)
    args = parser.parse_args()
    out = args.results
    cfg = read_config(out / "configuration.json")
    require(cfg == read_config(CONFIG), "Config drift")
    env = read_config(out / "environment.json")
    require(hashlib.sha256(CONFIG.read_bytes()).hexdigest() == env["config_sha256"], "Config hash")
    manifest = read_config(out / "raw/manifest.json")
    runs, classes, weights = [pd.read_csv(out / "raw" / (name+".csv")) for name in
                               ("runs","per_class","weights")]
    require(not runs.duplicated(KEYS).any(), "Duplicate run")
    require(set(expected_keys(cfg)) == set(runs[KEYS].itertuples(index=False, name=None)), "Grid")
    require(runs.status.value_counts().to_dict() == env["statuses"], "Run status totals")
    require(set(runs.status) <= {"ok", "empty_test", "empty_adaptation"}, "Unexpected status")
    check_splits(cfg, manifest, runs, weights)
    check_metrics(runs, classes, cfg)
    checked = check_rank_masks(cfg, runs)
    groups = check_tables(runs, out / "tables")
    figures = check_figures(out / "figures")
    lines = [f"PASS configuration and experiment matrix: {len(runs)} unique rows, {env['statuses']}",
             f"PASS disjoint roles, nested selection, subset, weights and ESS: {len(manifest)} splits",
             f"PASS metrics, baseline masks, monotonicity and {len(classes)} class records",
             f"PASS alternate weighted tail calculation: {checked} mask hashes and infinity rates",
             f"PASS {groups} aggregate rows, paired summaries and clipping grid",
             f"PASS {figures} PDF/PNG pairs, PNG integrity and 300 dpi resolution"]
    if args.repeat:
        check_repeat(out, args.repeat)
        lines.append("PASS independent repeat: exact split IDs, masks, weights, class counts "
                     "and all non-timing run fields")
    print("\n".join(lines))
    (out / "validation.txt").write_text("\n".join(lines)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
