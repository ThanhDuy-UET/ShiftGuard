"""Execute the complete frozen Phase 2 matrix, logging timings and provenance."""
import argparse
import hashlib
import importlib.metadata as md
import platform
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_info, threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from shiftguard.experiment import run_split
from shiftguard.paths import CONFIG, KEYS, RESULTS, read_config, save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, default=RESULTS)
    args = parser.parse_args()
    cfg = read_config(args.config)
    out = args.output / "raw"
    out.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    started = datetime.now(timezone.utc).isoformat()
    rows, classes, weights, splits, messages = [], [], [], [], []
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        pools = [{k: p.get(k) for k in ("internal_api", "version", "num_threads")}
                 for p in threadpool_info()]
        for dataset in cfg["datasets"]:
            for seed in cfg["seeds"]:
                r, c, w, audit = run_split(dataset, seed, cfg)
                rows.extend(r)
                classes.extend(c)
                weights.extend(w)
                splits.append(audit)
                msg = f"{dataset:15} seed={seed:3} rows={len(r)} ok={sum(x['status']=='ok' for x in r)}"
                print(msg, flush=True)
                messages.append(msg)
    runs = pd.DataFrame(rows)
    if runs.duplicated(KEYS).any():
        raise RuntimeError("Duplicate experiment key")
    runs.to_csv(out / "runs.csv", index=False)
    pd.DataFrame(classes).to_csv(out / "per_class.csv", index=False)
    pd.concat(weights, ignore_index=True).to_csv(out / "weights.csv", index=False)
    save_json(out / "manifest.json", splits)
    save_json(args.output / "configuration.json", cfg)
    packages = ("numpy", "scipy", "scikit-learn", "pandas", "matplotlib", "joblib",
                "threadpoolctl", "pytest", "pillow", "fonttools", "contourpy", "cycler",
                "kiwisolver", "python-dateutil", "packaging", "pyparsing", "pytz", "tzdata")
    metadata = dict(start_utc=started, run_seconds=perf_counter() - start,
                    python=platform.python_version(), os=platform.platform(),
                    machine=platform.machine(), threads=pools,
                    packages={p: md.version(p) for p in packages},
                    config_sha256=hashlib.sha256(args.config.read_bytes()).hexdigest(),
                    rows=len(runs), statuses=runs.status.value_counts().to_dict())
    save_json(args.output / "environment.json", metadata)
    messages.append(f"Completed {len(runs)} rows in {metadata['run_seconds']:.3f} s")
    print(messages[-1])
    (args.output / "execution.txt").write_text("\n".join(messages) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
