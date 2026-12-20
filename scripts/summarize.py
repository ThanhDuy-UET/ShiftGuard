"""Rebuild tables and publication figures using saved CSVs, without refitting."""
import argparse
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from shiftguard.paths import RESULTS, read_config
from shiftguard.summary import write_tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--tables-only", action="store_true")
    args = parser.parse_args()
    out = args.results
    cfg = read_config(out / "configuration.json")
    runs = pd.read_csv(out / "raw" / "runs.csv")
    classes = pd.read_csv(out / "raw" / "per_class.csv")
    tables = write_tables(runs, classes, out / "tables", cfg)
    print({name: len(table) for name, table in tables.items()})
    if not args.tables_only:
        from shiftguard.plots import render
        weights = pd.read_csv(out / "raw" / "weights.csv")
        render(runs, weights, tables, out / "figures")


if __name__ == "__main__":
    main()
