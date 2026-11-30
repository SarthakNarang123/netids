"""Paths and helpers shared by the experiment scripts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import netids  # noqa: E402,F401  (sets thread limits before NumPy loads)

RAW = ROOT / "data" / "raw"
CLEAN = ROOT / "data" / "unsw_nb15_clean.parquet"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
SEEDS = (0, 1, 2)
TRAIN_ROWS = 300_000


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1), encoding="utf-8")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))
