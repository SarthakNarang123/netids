"""Clean the raw files into one table and record dataset statistics."""

from __future__ import annotations

from _common import CLEAN, RAW, RESULTS, write_json

import pandas as pd

from netids.data import clean


def main() -> None:
    raw = pd.concat([pd.read_parquet(p) for p in sorted(RAW.glob("mouwiya_*.parquet"))],
                    ignore_index=True)
    duplicates = int(raw.duplicated().sum())
    df = clean(raw)
    df.to_parquet(CLEAN, index=False)
    day = pd.to_datetime(df["Stime"], unit="s").dt.date.astype(str)
    counts = pd.crosstab(df["attack_cat"].astype(str), df["capture"])
    by_day = df.groupby(day)["label"].agg(["size", "sum"])
    write_json(RESULTS / "dataset.json", {
        "rows": len(df), "published_rows": 2_540_044, "columns": list(map(str, raw.columns)),
        "by_day": {d: {"rows": int(r["size"]), "attacks": int(r["sum"])}
                   for d, r in by_day.iterrows()},
        "class_by_capture": {c: [int(v) for v in row] for c, row in counts.iterrows()},
        "exact_duplicate_rows": duplicates,
    })
    print(counts, "\nexact duplicate rows:", duplicates)


if __name__ == "__main__":
    main()
