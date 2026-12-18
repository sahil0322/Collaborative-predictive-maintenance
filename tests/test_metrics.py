import numpy as np
from src.evaluation.metrics import mae, rmse, cmapss_score, improvement_pct, interval_coverage
from src.evaluation.statistics import paired_compare, rule_supported
import pandas as pd


def test_hand_computed_values():
    y, p = np.array([100., 50., 10.]), np.array([90., 60., 10.])
    assert np.isclose(mae(y, p), 20 / 3)
    assert np.isclose(rmse(y, p), np.sqrt(200 / 3))
    # d = p - y = [-10, 10, 0] -> (e^{10/13}-1) + (e^{1}-1) + 0
    assert np.isclose(cmapss_score(y, p), (np.exp(10 / 13) - 1) + (np.exp(1.0) - 1))
    assert np.isclose(improvement_pct(10, 8), 20.0)
    assert interval_coverage([5, 5], [0, 6], [10, 9]) == 0.5


def test_score_penalises_late_more_than_early():
    assert cmapss_score([50.0], [60.0]) > cmapss_score([50.0], [40.0])


def test_decision_rule():
    rng = np.random.default_rng(0)
    n = 200
    df = pd.DataFrame({"engine_id": [f"e{i}" for i in range(n)], "y_cap": 0.0, "y_true": 0.0,
                       "a": rng.normal(20, 3, n), "b": rng.normal(10, 3, n), "c": rng.normal(20, 3, n)})
    assert rule_supported(paired_compare(df, "a", "b", n_boot=300))
    assert not rule_supported(paired_compare(df, "a", "c", n_boot=300))
