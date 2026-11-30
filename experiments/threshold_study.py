"""Train January, test February: how much does the choice of calibration traffic matter?

Each detector is refitted exactly as in ``run.py`` and its 1% FPR threshold is set from
three different sets of benign flows:
  latest    the latest 20% of January (the protocol in ``run.py``),
  holdout   January flows drawn at random from the fit period but not used for fitting,
  oracle    the February test benign flows themselves (not deployable; isolates ranking).
Also records which kinds of benign February flows raise the false alarms.
"""

from __future__ import annotations

from _common import CLEAN, RESULTS, SEEDS, write_json

import numpy as np
import pandas as pd

from netids.data import sample, time_split
from netids.features import Encoder, feature_columns
from netids.metrics import evaluate
from netids.models import ANOMALY, SUPERVISED
from run import build, split


def january_attack_timeline(df) -> list[dict]:
    jan = np.flatnonzero(df.capture.to_numpy() == 0)
    order = jan[np.argsort(df.Stime.to_numpy()[jan], kind="stable")]
    out = []
    for chunk in np.array_split(order, 10):
        t = df.Stime.to_numpy()[chunk]
        out.append({"start": str(pd.to_datetime(t.min(), unit="s")),
                    "rows": len(chunk), "attacks": int(df.label.to_numpy()[chunk].sum())})
    return out


def main() -> None:
    df = pd.read_parquet(CLEAN)
    y = df.label.to_numpy()
    cats = df.attack_cat.astype(str).to_numpy()
    columns = feature_columns(df)
    out: dict = {"january_deciles": january_attack_timeline(df), "models": {}}
    for name in ("ttl_rule",) + SUPERVISED + ANOMALY:
        rows = out["models"][name] = {"latest": [], "holdout": [], "oracle": []}
        for seed in SEEDS:
            fit, val, test = split(df, "capture_ab", seed)
            hold = sample(np.setdiff1d(time_split(df, 0)[0], fit), 200_000, seed)
            model, kind, cols = build(name, seed, columns)
            enc = Encoder(cols, kind).fit(df.iloc[fit])
            model.fit(enc.transform(df.iloc[fit]), y[fit])
            score = {k: model.score(enc.transform(df.iloc[i]))
                     for k, i in (("latest", val), ("holdout", hold), ("oracle", test))}
            for key, idx in (("latest", val), ("holdout", hold), ("oracle", test)):
                m = evaluate(y[test], score["oracle"], cats[test], y[idx], score[key])
                rows[key].append({k: m[k] for k in
                                  ("test_fpr", "detection_rate", "precision", "per_class_recall")})
            if name == "grad_boost" and seed == 0:
                benign = test[y[test] == 0]
                alarm = score["oracle"][y[test] == 0] > evaluate(
                    y[test], score["oracle"], cats[test], y[val], score["latest"])["threshold"]
                out["false_alarm_profile"] = {
                    col: {
                        group: {str(k): float(v) for k, v in
                                df[col].iloc[idx].astype(str).value_counts(normalize=True)
                                .head(4).items()}
                        for group, idx in (("false_alarms", benign[alarm]),
                                           ("january_validation", val))
                    }
                    for col in ("sttl", "proto", "state", "service")
                }
            print(name, seed, {k: round(v[-1]["test_fpr"], 4) for k, v in rows.items()},
                  flush=True)
    write_json(RESULTS / "thresholds.json", out)


if __name__ == "__main__":
    main()
