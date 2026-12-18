import copy
import numpy as np
from src.data.fleet import build_fleet
from src.data.pipeline import prepare_fleet_data
from src.data.loader import SENSORS
from src.features.feature_engineering import build_features, feature_names
import pandas as pd


def test_normaliser_uses_training_engines_only(cfg, data, catalog):
    """Changing test (and validation) data must not change any training-engine feature."""
    fleet = build_fleet(cfg, catalog, "H1", 1)
    a = prepare_fleet_data(data, fleet, cfg)
    mod = copy.deepcopy(data)
    for sd in mod.values():
        sd.test[SENSORS] = sd.test[SENSORS] * 10 + 5
    b = prepare_fleet_data(mod, fleet, cfg)
    tr = [e for s in fleet.site_train for e in s]
    assert np.array_equal(a.X[a.rows(tr)], b.X[b.rows(tr)])
    assert a.sensors == b.sensors


def test_rolling_features_use_no_future_cycles():
    rng = np.random.default_rng(0)
    n = 60
    df = pd.DataFrame({"engine_id": "E", "cycle": np.arange(1, n + 1), "z_s2": rng.normal(size=n), "z_s3": rng.normal(size=n),
                       "opz1": 0.0, "opz2": 0.0, "opz3": 0.0})
    X1, _ = build_features(df, ["s2", "s3"], window=10, lag=5)
    df2 = df.copy()
    df2.loc[40:, ["z_s2", "z_s3"]] += 100.0            # alter only rows 40+
    X2, _ = build_features(df2, ["s2", "s3"], window=10, lag=5)
    assert np.array_equal(X1[:40], X2[:40])
    assert not np.array_equal(X1[40:], X2[40:])


def test_feature_matrix_shape_and_finite(cfg, data, fleet_h1):
    fd = prepare_fleet_data(data, fleet_h1, cfg)
    assert fd.X.shape[1] == len(feature_names(fd.sensors)) == len(fd.names)
    assert np.isfinite(fd.X).all()
    assert len(fd.sensors) == 14
