"""Feature sets and train-fitted encoders."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import CATEGORICAL, IDENTIFIERS, TARGETS

TTL_FEATURES = ["sttl", "dttl", "ct_state_ttl"]
LEAKY_FEATURES = ["srcip", "dstip", "sport", "dsport"]


def feature_columns(df: pd.DataFrame, variant: str = "flow") -> list[str]:
    """Model inputs for a variant.

    ``flow``: everything except identifiers, timestamps and targets.
    ``no_ttl``: also drops the TTL-derived columns.
    ``no_ttl_ct``: also drops the ``ct_*`` connection-history counters.
    ``with_ids``: ``flow`` plus addresses and ports (deliberately leaky).
    """
    flow = [c for c in df.columns if c not in IDENTIFIERS + TARGETS + ["capture"]]
    if variant == "flow":
        return flow
    if variant == "no_ttl":
        return [c for c in flow if c not in TTL_FEATURES]
    if variant == "no_ttl_ct":
        return [c for c in flow if c not in TTL_FEATURES and not c.startswith("ct_")]
    if variant == "with_ids":
        return flow + LEAKY_FEATURES
    raise ValueError(f"unknown variant {variant!r}")


class Encoder:
    """Turns a frame into a float32 matrix using statistics from the training rows only.

    ``kind='tree'``: categoricals become integer codes (unseen values get -1).
    ``kind='linear'``: categoricals are one-hot over the ``top_k`` training values plus
    "other"; numerics are ``log1p``-compressed and standardised.
    """

    def __init__(self, columns: list[str], kind: str = "tree", top_k: int = 12) -> None:
        if kind not in ("tree", "linear"):
            raise ValueError(kind)
        self.columns, self.kind, self.top_k = columns, kind, top_k
        self.categorical = [c for c in columns if c in CATEGORICAL + ["srcip", "dstip"]]
        self.numeric = [c for c in columns if c not in self.categorical]

    def fit(self, df: pd.DataFrame) -> "Encoder":
        self.vocab = {}
        for c in self.categorical:
            counts = df[c].astype(str).value_counts()
            values = counts.index[: self.top_k] if self.kind == "linear" else counts.index
            self.vocab[c] = pd.Index(sorted(values))
        if self.kind == "linear":
            x = self._log(df)
            self.mean = x.mean(axis=0)
            self.std = x.std(axis=0)
            self.std[self.std < 1e-9] = 1.0  # constant columns
        return self

    def _log(self, df: pd.DataFrame) -> np.ndarray:
        x = df[self.numeric].to_numpy(dtype=np.float64)
        return np.sign(x) * np.log1p(np.abs(x))

    def _codes(self, df: pd.DataFrame, c: str) -> np.ndarray:
        return self.vocab[c].get_indexer(df[c].astype(str))

    @property
    def names(self) -> list[str]:
        if self.kind == "tree":
            return self.numeric + self.categorical
        hot = [f"{c}={v}" for c in self.categorical for v in [*self.vocab[c], "other"]]
        return self.numeric + hot

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if self.kind == "tree":
            parts = [df[self.numeric].to_numpy(dtype=np.float32)]
            parts += [self._codes(df, c).astype(np.float32)[:, None] for c in self.categorical]
            return np.hstack(parts)
        # Clip so that a value far outside the training range cannot dominate.
        parts = [np.clip((self._log(df) - self.mean) / self.std, -10, 10).astype(np.float32)]
        for c in self.categorical:
            k = len(self.vocab[c])
            codes = self._codes(df, c)
            hot = np.zeros((len(df), k + 1), dtype=np.float32)
            hot[np.arange(len(df)), np.where(codes < 0, k, codes)] = 1.0
            parts.append(hot)
        return np.hstack(parts)
