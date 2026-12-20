# ShiftGuard: Adaptive Conformal Prediction under Distribution Shift

**ShiftGuard: Dự đoán Conformal thích nghi trước sự dịch chuyển phân phối dữ liệu.**

VNU-UET undergraduate research project on conformal classification under controlled covariate shift. This repository contains the code, tests, configurations, numerical results and figures for the study.

At 90% target coverage, logistic regression and shift factor 8, estimated weighting raised mean coverage from **74.43% to 89.90%** on Digits and from **79.45% to 90.53%** on Breast Cancer. A fixed cap of 2 reduced average set size but hurt coverage in the rare-region test. ShiftGuard is an empirical clipping rule with no new coverage theorem.

![Mean coverage over ten seeds under increasing covariate shift](results/figures/coverage_logistic.png)

| Start here | Contents |
|---|---|
| [Methodology](METHODOLOGY.md) | Coverage argument, oracle weights and estimation error |
| [Experiment protocol](EXPERIMENT_PROTOCOL.md) | Data roles, seeds, metrics and validation |
| [Phase 2 configuration](configs/phase2.json) | Executed settings. The [Phase 1 design](configs/protocol.json) is archived. |
| [Experimental results](EXPERIMENT_RESULTS.md) | Observed coverage, efficiency, sensitivity and failure cases |
| [References](references.bib) | Eight BibTeX records |

## Reproduction

Run from the repository root using CPython 3.12 with the dependencies installed. Use a separate working copy to preserve the measured runtimes of this release.

```powershell
py -3.12 scripts/reproduce.py
```

For a clean environment on Windows, use these PowerShell commands instead.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/reproduce.py
```

The datasets ship with scikit-learn. After package installation all computations run locally. Use Python 3.12 on other platforms with the same requirements. The [tested environment](results/environment.json) records versions, thread counts and the configuration hash. Floating-point results can differ across platforms.

The command replaces generated outputs under `results/`, writes a second run to ignored `tmp/repeat/`, checks exact agreement of non-timing fields and regenerates the Vietnamese results note. It does not train on evaluation labels. If any step fails, the command stops. To run individual stages in order, use the following commands in PowerShell with the tested interpreter.

```powershell
py -3.12 -m pytest -q -rA --tb=short | Set-Content -Encoding utf8 results/tests.txt
if ($LASTEXITCODE -ne 0) { throw "Tests failed" }
py -3.12 scripts/run_experiments.py
py -3.12 scripts/run_experiments.py --output tmp/repeat
py -3.12 scripts/summarize.py
py -3.12 scripts/validate.py --repeat tmp/repeat
py -3.12 scripts/write_results.py
```

## Design and implementation

The experiment uses ten paired seeds, 90% and 95% targets, a logistic classifier and a random forest. The six disjoint roles separate training, shift design, source reference, calibration, unlabeled adaptation and testing. One logistic margin defines the target populations for both classifiers. The feature-only selection stress test favors low average pixel intensity on Digits and larger mean radius on Breast Cancer. These are controlled simulations on real data.

| Module | Responsibility |
|---|---|
| [data](src/shiftguard/data.py) and [model](src/shiftguard/model.py) | Seeded partitioning and train-only preprocessing and fitting |
| [shift](src/shiftguard/shift.py) and [ratios](src/shiftguard/ratios.py) | Sampling, oracle weights, logistic domain odds with prior correction, clipping |
| [conformal](src/shiftguard/conformal.py) | Order statistics, test-point mass at infinity, tied and empty sets |
| [experiment](src/shiftguard/experiment.py) and [metrics](src/shiftguard/metrics.py) | Freeze predictions before evaluation and record class support |
| [summary](src/shiftguard/summary.py) and [plots](src/shiftguard/plots.py) | Paired differences, aggregation, PDF and 300 dpi PNG figures |
| [Tests](tests/) and [output validator](scripts/validate.py) | Mathematical examples, leakage checks, counts and repeatability |

## Output guide

- [Raw runs](results/raw/runs.csv) contain 2,880 unique combinations of dataset, classifier, seed, branch, tilt, target, method and cap. A cap of 0 denotes no clipping. A tilt of 0 labels the smooth selection scenario. Timings are in milliseconds, coverage and deviation are fractions.
- [Per-class runs](results/raw/per_class.csv) record class counts and coverage. Absent classes have missing coverage. [Calibration weights](results/raw/weights.csv) store proportional oracle and estimated weights without individual outcomes. The [manifest](results/raw/manifest.json) records splits, retained row IDs, domain counts and design thresholds.
- [Summary](results/tables/summary.csv), [paired differences](results/tables/paired.csv), [per-class summary](results/tables/per_class.csv), [clipping sensitivity](results/tables/clipping.csv) and [selected failures](results/tables/failures.csv) are separate tables. The paired differences use the reference named in the comparison column. Standard deviations quantify variation across splits.
- [Figures](results/figures/) contain 14 matched PDF and PNG pairs. [Execution](results/execution.txt), [pytest](results/tests.txt) and [validation](results/validation.txt) logs describe the delivered run.

The validator recomputes the prediction masks using weighted tail probabilities, independently of the quantile implementation. It checks their hashes and infinity rates against all 2,880 runs without requesting held-out labels.

The worst-class metric is the minimum over represented classes for each seed. A mean near nominal coverage can hide large deviations across seeds. Coverage is marginal, and the breast cancer dataset is a research benchmark only.

## Check the published results

Run the following from the repository root in the Python 3.12 environment described above. The validation compares non-timing fields against a new run without replacing the original CSV files.

~~~sh
python -m pytest -q
python scripts/run_experiments.py --output tmp/recheck
python scripts/validate.py --repeat tmp/recheck
python scripts/review_load.py
~~~

The last command reproduces the supplementary manual review analysis for Digits. A hypothetical reviewer receives every empty or multi-label set. This descriptive rate is computed from prediction sets and does not measure human decisions.

## Data and rights

The scikit-learn loaders supply the benchmark observations. The experiments partition and reweight these data. See Alpaydin and Kaynak, [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), and Wolberg and colleagues, [Breast Cancer Wisconsin (Diagnostic)](https://doi.org/10.24432/C5DW2B), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). No standalone dataset download is bundled.

**All rights reserved** for original project materials. See [LICENSE](LICENSE). Third-party materials retain their own terms.
