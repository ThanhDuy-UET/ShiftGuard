"""Shared locations and serialization for the local research artifact."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs" / "phase2.json"
RESULTS = ROOT / "results"
KEYS = ["dataset", "classifier", "seed", "branch", "tilt", "target", "method", "cap"]
GROUP = [c for c in KEYS if c != "seed"]


def read_config(path=CONFIG):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                    encoding="utf-8")
