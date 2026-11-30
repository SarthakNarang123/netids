import numpy as np
import pandas as pd
import pytest

from netids.data import clean, halves, sample, time_split
from netids.features import Encoder, feature_columns
from netids.metrics import evaluate, fpr_at_tpr, threshold_for_fpr
from netids.models import ANOMALY, ENCODING, SUPERVISED, make_model
from netids.shapley import shapley_values


def raw_frame(n=600, seed=0):
    """Synthetic records in the raw schema, including its formatting quirks."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.3).astype(int)
    early = np.arange(n) < n // 2
    return pd.DataFrame({
        "srcip": ["1.1.1.1"] * n, "sport": ["0x000b"] + ["80"] * (n - 1),
        "dstip": ["2.2.2.2"] * n, "dsport": ["-"] + ["53"] * (n - 1),
        "proto": rng.choice(["tcp", "udp"], n), "state": rng.choice(["FIN", "CON "], n),
        "service": ["-"] * n,
        "sbytes": rng.exponential(100, n) + 500 * y, "sttl": 31 + 200 * y,
        "dttl": 29, "ct_state_ttl": y, "ct_srv_src": rng.integers(1, 9, n),
        "ct_ftp_cmd": [" "] * n,
        "Stime": np.where(early, 1421927414, 1424219000) + rng.integers(0, 1000, n),
        "Ltime": 1424219999,
        "attack_cat": np.where(y == 1, rng.choice([" Fuzzers ", "Backdoors", "Backdoor"], n),
                               None),
        "label": y,
    })


@pytest.fixture(scope="module")
def df():
    return clean(raw_frame())


def test_clean(df):
    assert set(df.attack_cat.unique()) == {"Normal", "Fuzzers", "Backdoor"}
    assert df.sport.iloc[0] == 11 and df.dsport.iloc[0] == -1
    assert (df.ct_ftp_cmd == 0).all()
    assert set(df.state.unique()) == {"fin", "con"}
    assert df.capture.sum() == 300


def test_splits_do_not_overlap(df):
    fit, val = time_split(df, 0)
    assert not set(fit) & set(val) and len(fit) + len(val) == 300
    assert df.Stime.to_numpy()[fit].max() <= df.Stime.to_numpy()[val].min()
    assert (df.capture.to_numpy()[np.r_[fit, val]] == 0).all()
    a, b = halves(df, 1, 0)
    assert not set(a) & set(b) and len(a) + len(b) == 300
    assert len(np.unique(sample(a, 50, 1))) == 50


def test_feature_variants(df):
    flow = feature_columns(df)
    assert not {"srcip", "sport", "dstip", "dsport", "Stime", "Ltime", "label",
                "attack_cat", "capture"} & set(flow)
    assert "sttl" not in feature_columns(df, "no_ttl")
    assert not any(c.startswith("ct_") for c in feature_columns(df, "no_ttl_ct"))
    assert "srcip" in feature_columns(df, "with_ids")


@pytest.mark.parametrize("kind", ["tree", "linear"])
def test_encoder_uses_training_statistics_only(df, kind):
    train = df.iloc[:300]
    enc = Encoder(feature_columns(df), kind).fit(train)
    unseen = df.iloc[300:].copy()
    unseen["proto"] = "never-seen"
    x = enc.transform(unseen)
    assert x.shape == (300, len(enc.names)) and np.isfinite(x).all()
    if kind == "tree":
        assert (x[:, enc.names.index("proto")] == -1).all()
    else:
        assert (x[:, enc.names.index("proto=other")] == 1).all()
        np.testing.assert_allclose(enc.transform(train)[:, : len(enc.numeric)].mean(0), 0,
                                   atol=1e-5)


def test_threshold_and_fpr():
    benign = np.arange(100.0)
    t = threshold_for_fpr(benign, 0.05)
    assert (benign > t).mean() == 0.05
    assert (benign > threshold_for_fpr(benign, 0.0)).sum() == 0
    y = np.array([0, 0, 0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.8, 0.5, 0.9])
    assert fpr_at_tpr(y, s, 0.5) == 0.0
    assert fpr_at_tpr(y, s, 1.0) == 0.25


def test_evaluate_per_class():
    y = np.array([0, 0, 1, 1])
    r = evaluate(y, np.array([0.0, 0.1, 0.9, 0.05]), ["Normal", "Normal", "A", "B"], y,
                 np.array([0.0, 0.1, 1, 1]), target_fpr=0.0)
    assert r["per_class_recall"] == {"A": 1.0, "B": 0.0}
    assert r["test_fpr"] == 0.0 and r["detection_rate"] == 0.5


@pytest.mark.parametrize("name", SUPERVISED + ANOMALY)
def test_models_rank_attacks_higher(df, name):
    enc = Encoder(feature_columns(df), ENCODING[name]).fit(df)
    x, y = enc.transform(df), df.label.to_numpy()
    s = make_model(name, 0).fit(x, y).score(x)
    assert s[y == 1].mean() > s[y == 0].mean()


def test_shapley_matches_known_cases():
    rng = np.random.default_rng(0)
    w = np.array([2.0, -1.0, 0.0, 0.5])
    x, bg = rng.normal(size=(3, 4)), rng.normal(size=(1, 4))
    phi = shapley_values(lambda z: z @ w, x, bg, n_permutations=20)
    np.testing.assert_allclose(phi, (x - bg) * w, atol=1e-12)

    def product(z):
        return z[:, 0] * z[:, 1]

    phi = shapley_values(product, x, bg, n_permutations=500)
    np.testing.assert_allclose(phi.sum(1), product(x) - product(bg), atol=1e-9)
    assert np.allclose(phi[:, 2:], 0)
