"""Loading and cleaning the UNSW-NB15 flow records, and the capture-based splits."""

from __future__ import annotations

import numpy as np
import pandas as pd

CATEGORICAL = ["proto", "state", "service"]
# Identify hosts, sockets or wall-clock time. Never model inputs (except in the leakage ablation).
IDENTIFIERS = ["srcip", "sport", "dstip", "dsport", "Stime", "Ltime"]
TARGETS = ["attack_cat", "label"]
# The two captures are weeks apart; any instant between them separates them.
CAPTURE_BOUNDARY = pd.Timestamp("2015-02-01").timestamp()
# Spelling variants present in the raw files.
CATEGORY_FIXES = {"Backdoors": "Backdoor"}


def _to_number(s: pd.Series) -> pd.Series:
    """Numeric conversion that also reads hexadecimal ports such as ``0x000b``."""
    out = pd.to_numeric(s, errors="coerce").astype("float64")
    bad = out.isna() & s.notna()
    if bad.any():
        def parse(v):
            try:
                return float(int(str(v).strip(), 16))
            except ValueError:
                return np.nan
        out.loc[bad] = s[bad].map(parse).astype("float64")
    return out


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Typed copy of the raw records with normalised labels and a ``capture`` column.

    Missing numeric values (blank counters for non-HTTP/FTP flows) become 0; unparseable
    ports become -1. ``capture`` is 0 for January 2015 and 1 for February 2015.
    """
    df = raw.copy()
    cat = df["attack_cat"].astype("object").fillna("").map(lambda v: str(v).strip())
    cat = cat.replace(CATEGORY_FIXES).replace({"": "Normal", "nan": "Normal", "None": "Normal"})
    df["attack_cat"] = cat.astype("category")
    df["label"] = df["label"].astype(np.int8)
    for col in CATEGORICAL:
        df[col] = df[col].astype("object").fillna("-").map(lambda v: str(v).strip().lower())
        df[col] = df[col].astype("category")
    for col in ("srcip", "dstip"):
        df[col] = df[col].astype("category")
    for col in ("sport", "dsport"):
        df[col] = _to_number(df[col]).fillna(-1).astype(np.int64)
    skip = set(CATEGORICAL + TARGETS + ["srcip", "dstip", "sport", "dsport"])
    for col in [c for c in df.columns if c not in skip]:
        values = _to_number(df[col]).fillna(0)
        df[col] = values.astype(np.int64 if col in ("Stime", "Ltime") else np.float32)
    df["capture"] = (df["Stime"] >= CAPTURE_BOUNDARY).astype(np.int8)
    return df


def time_split(df: pd.DataFrame, capture: int, val_frac: float = 0.2):
    """Row indices of one capture split in time: earlier part to fit, latest to validate."""
    idx = np.flatnonzero(df["capture"].to_numpy() == capture)
    order = idx[np.argsort(df["Stime"].to_numpy()[idx], kind="stable")]
    cut = int(round(len(order) * (1 - val_frac)))
    return order[:cut], order[cut:]


def halves(df: pd.DataFrame, capture: int, seed: int):
    """Random disjoint halves of one capture (the shared test set and the 'leaked' pool)."""
    idx = np.flatnonzero(df["capture"].to_numpy() == capture)
    perm = np.random.default_rng(seed).permutation(idx)
    return perm[: len(perm) // 2], perm[len(perm) // 2 :]


def sample(idx: np.ndarray, n: int, seed: int) -> np.ndarray:
    """Uniform sample without replacement (all of ``idx`` if it is smaller than ``n``)."""
    if len(idx) <= n:
        return idx
    return np.random.default_rng(seed).choice(idx, size=n, replace=False)
