"""What gradient boosting keys on: permutation importance and sampled Shapley values."""

from __future__ import annotations

from _common import CLEAN, RESULTS, SEEDS, write_json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from netids.data import sample, time_split
from netids.features import Encoder, feature_columns
from netids.models import make_model
from netids.shapley import shapley_values
from run import split


def permutation_drop(model, x, y, seed):
    """Fall in average precision when one column is shuffled."""
    rng = np.random.default_rng(seed)
    base = average_precision_score(y, model.score(x))
    drops = []
    for j in range(x.shape[1]):
        z = x.copy()
        z[:, j] = rng.permutation(z[:, j])
        drops.append(base - average_precision_score(y, model.score(z)))
    return float(base), drops


def main() -> None:
    df = pd.read_parquet(CLEAN)
    y_all = df.label.to_numpy()
    cats = df.attack_cat.astype(str).to_numpy()
    out: dict = {}
    for variant in ("flow", "no_ttl"):
        cols = feature_columns(df, variant)
        res = out[variant] = {"permutation": {"jan_holdout": [], "feb_test": []}, "base": []}
        for seed in SEEDS:
            fit, _, test = split(df, "capture_ab", seed)
            enc = Encoder(cols, "tree").fit(df.iloc[fit])
            model = make_model("grad_boost", seed).fit(enc.transform(df.iloc[fit]), y_all[fit])
            res["features"] = enc.names
            # January flows not used for fitting (the latest-20% window holds no attacks).
            holdout = np.setdiff1d(time_split(df, 0)[0], fit)
            bases = {}
            for key, idx in (("jan_holdout", holdout), ("feb_test", test)):
                idx = sample(idx, 60_000, seed)
                bases[key], drops = permutation_drop(model, enc.transform(df.iloc[idx]),
                                                     y_all[idx], seed)
                res["permutation"][key].append(drops)
            res["base"].append(bases)
            print(variant, seed, bases, flush=True)
            if seed:
                continue
            # Shapley values of the log-odds for February rows, against a January background.
            rng = np.random.default_rng(0)
            background = enc.transform(df.iloc[rng.choice(fit, 500, replace=False)])
            groups = {c: test[cats[test] == c] for c in
                      ("Normal", "Generic", "Exploits", "Fuzzers", "DoS", "Reconnaissance")}
            shap = res["shapley"] = {}
            for name, idx in groups.items():
                rows = enc.transform(df.iloc[rng.choice(idx, 80, replace=False)])
                phi = shapley_values(model.estimator.decision_function, rows,
                                     background.astype(np.float64), n_permutations=40)
                shap[name] = {"mean": phi.mean(0).tolist(), "mean_abs": np.abs(phi).mean(0).tolist()}
    write_json(RESULTS / "importance.json", out)


if __name__ == "__main__":
    main()
