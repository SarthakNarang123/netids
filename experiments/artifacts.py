"""Look for shortcuts in the data: TTL values, single-feature separability, hosts, duplicates."""

from __future__ import annotations

from _common import CLEAN, RAW, RESULTS, write_json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from netids.features import feature_columns


def main() -> None:
    df = pd.read_parquet(CLEAN)
    out: dict = {}

    out["sttl"] = {}
    for cap in (0, 1):
        for lab in (0, 1):
            v = df.loc[(df.capture == cap) & (df.label == lab), "sttl"].astype(int)
            out["sttl"][f"{cap}_{lab}"] = {
                str(k): float(f) for k, f in v.value_counts(normalize=True).head(6).items()}

    # How well one numeric column ranks attacks on its own (direction chosen on January).
    single = []
    jan = df.capture == 0
    for col in feature_columns(df):
        if df[col].dtype.name == "category":
            continue
        a = roc_auc_score(df.label[jan], df[col][jan])
        b = roc_auc_score(df.label[~jan], df[col][~jan])
        sign = 1 if a >= 0.5 else -1
        single.append({"feature": col, "auc_jan": a if sign > 0 else 1 - a,
                       "auc_feb": b if sign > 0 else 1 - b})
    out["single_feature_auc"] = sorted(single, key=lambda r: -r["auc_jan"])

    # Which source hosts send the attacks.
    attack_hosts = df.loc[df.label == 1, "srcip"].astype(str).value_counts()
    benign_hosts = set(df.loc[df.label == 0, "srcip"].astype(str).unique())
    top = attack_hosts[attack_hosts > 0].head(6)
    out["attack_source_hosts"] = {
        "n_hosts": int((attack_hosts > 0).sum()),
        "top": {h: int(n) for h, n in top.items()},
        "top4_share": float(attack_hosts.head(4).sum() / attack_hosts.sum()),
        "top4_also_send_benign": [h for h in attack_hosts.head(4).index if h in benign_hosts],
        "benign_rows_from_top4": int(((df.label == 0)
                                      & df.srcip.astype(str).isin(attack_hosts.head(4).index)).sum()),
    }

    # Duplicates: identical raw records, and identical model-visible feature vectors.
    raw = pd.concat([pd.read_parquet(p) for p in sorted(RAW.glob("mouwiya_*.parquet"))],
                    ignore_index=True)
    exact = raw.duplicated(keep="first").to_numpy()
    features = pd.util.hash_pandas_object(df[feature_columns(df)], index=False)
    repeat = features.duplicated(keep="first").to_numpy()
    both = pd.DataFrame({"h": features, "label": df.label}).groupby("h").label.nunique()
    out["duplicates"] = {
        "exact_raw": int(exact.sum()),
        "exact_raw_attack": int(exact[df.label.to_numpy() == 1].sum()),
        "feature_repeats": int(repeat.sum()),
        "feature_repeats_attack": int(repeat[df.label.to_numpy() == 1].sum()),
        "attacks": int(df.label.sum()), "rows": len(df),
        "vectors_with_both_labels": int((both > 1).sum()),
        "feature_repeat_share_by_class": {
            c: float(repeat[(df.attack_cat.astype(str) == c).to_numpy()].mean())
            for c in sorted(df.attack_cat.astype(str).unique())},
    }
    write_json(RESULTS / "artifacts.json", out)
    for k in ("sttl", "attack_source_hosts", "duplicates"):
        print(k, out[k])
    print(out["single_feature_auc"][:8])


if __name__ == "__main__":
    main()
