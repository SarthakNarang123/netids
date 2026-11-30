"""Train and evaluate every (protocol, feature variant, model, seed). Resumable.

Protocols
  capture_ab  fit on the earlier 80% of January, threshold on the last 20%, test February.
  capture_ba  the reverse direction.
  mixed       leakage control: January fit rows plus a random half of February in the
              training pool; test on the other half of February.
  random      conventional random row split over both captures.
``capture_ab`` models are also scored on the same February half as ``mixed``
(``on_half``), which isolates the effect of having same-capture rows in training.
"""

from __future__ import annotations

import time

from _common import CLEAN, RESULTS, SEEDS, TRAIN_ROWS, write_json

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve
from sklearn.tree import DecisionTreeClassifier

from netids.data import halves, sample, time_split
from netids.features import Encoder, feature_columns
from netids.metrics import evaluate
from netids.models import ANOMALY, ENCODING, SUPERVISED, Supervised, make_model

RUNS = RESULTS / "runs"
BASE = ("ttl_rule",) + SUPERVISED
PLAN = [  # (protocol, variant, models)
    ("capture_ab", "flow", BASE + ANOMALY),
    ("mixed", "flow", BASE + ANOMALY),
    ("random", "flow", BASE),
    ("capture_ba", "flow", BASE),
] + [(p, v, ("logreg", "grad_boost"))
     for p in ("capture_ab", "mixed") for v in ("no_ttl", "no_ttl_ct", "with_ids")]


def split(df, protocol: str, seed: int):
    """Return (fit rows, validation rows, test rows)."""
    if protocol in ("capture_ab", "capture_ba"):
        a, b = (0, 1) if protocol == "capture_ab" else (1, 0)
        fit, val = time_split(df, a)
        test = np.flatnonzero(df["capture"].to_numpy() == b)
    elif protocol == "mixed":
        test, leaked = halves(df, 1, seed)
        pool = np.concatenate([time_split(df, 0)[0], leaked])
        pool = np.random.default_rng(seed).permutation(pool)
        cut = int(0.8 * len(pool))
        fit, val = pool[:cut], pool[cut:]
    else:
        perm = np.random.default_rng(seed).permutation(len(df))
        a, b = int(0.64 * len(df)), int(0.8 * len(df))
        fit, val, test = perm[:a], perm[a:b], perm[b:]
    return sample(fit, TRAIN_ROWS, seed), sample(val, 200_000, seed), test


def build(name: str, seed: int, columns):
    if name == "ttl_rule":  # baseline: a depth-3 tree that sees only the source TTL
        return Supervised(DecisionTreeClassifier(max_depth=3, random_state=seed)), "tree", ["sttl"]
    return make_model(name, seed), ENCODING[name], columns


def main() -> None:
    df = pd.read_parquet(CLEAN)
    y_all = df["label"].to_numpy()
    cats = df["attack_cat"].astype(str).to_numpy()
    # Hash of the model-visible values, to count test rows already seen in training.
    row_hash = pd.util.hash_pandas_object(df[feature_columns(df)], index=False).to_numpy()

    for seed in SEEDS:
        for protocol, variant, models in PLAN:
            todo = [m for m in models
                    if not (RUNS / f"{protocol}__{variant}__{m}__{seed}.json").exists()]
            if not todo:
                continue
            fit, val, test = split(df, protocol, seed)
            seen = np.isin(row_hash[test], row_hash[fit])
            columns = feature_columns(df, variant)
            cache: dict = {}
            for name in todo:
                t0 = time.perf_counter()
                model, kind, cols = build(name, seed, columns)
                key = (kind, tuple(cols))
                if key not in cache:
                    enc = Encoder(cols, kind).fit(df.iloc[fit])
                    cache[key] = [enc.transform(df.iloc[i]) for i in (fit, val, test)]
                x_fit, x_val, x_test = cache[key]
                model.fit(x_fit, y_all[fit])
                fit_s = time.perf_counter() - t0
                s_val, s_test = model.score(x_val), model.score(x_test)
                out = {
                    "protocol": protocol, "variant": variant, "model": name, "seed": seed,
                    "n_fit": len(fit), "fit_attacks": int(y_all[fit].sum()),
                    "n_val": len(val), "n_test": len(test),
                    "test": evaluate(y_all[test], s_test, cats[test], y_all[val], s_val),
                    "seen_fraction": float(seen.mean()),
                    "unseen": evaluate(y_all[test][~seen], s_test[~seen], cats[test][~seen],
                                       y_all[val], s_val),
                }
                if protocol == "capture_ab":
                    half, _ = halves(df, 1, seed)
                    pos = np.searchsorted(test, half)  # test is sorted
                    out["on_half"] = evaluate(y_all[half], s_test[pos], cats[half],
                                              y_all[val], s_val)
                if variant == "flow" and seed == 0:
                    p, r, _ = precision_recall_curve(y_all[test], s_test)
                    keep = np.unique(np.linspace(0, len(p) - 1, 600).astype(int))
                    out["pr_curve"] = {"precision": p[keep].tolist(), "recall": r[keep].tolist()}
                out["fit_seconds"] = fit_s
                out["seconds"] = time.perf_counter() - t0
                write_json(RUNS / f"{protocol}__{variant}__{name}__{seed}.json", out)
                m = out["test"]
                print(f"s{seed} {protocol:10s} {variant:9s} {name:13s} ap {m['pr_auc']:.4f} "
                      f"fpr@95 {m['fpr_at_95_dr']:.4f} dr {m['detection_rate']:.3f} "
                      f"fpr {m['test_fpr']:.4f} {out['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
