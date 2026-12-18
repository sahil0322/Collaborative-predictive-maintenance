import copy
import numpy as np
import pandas as pd
from src.evaluation.experiments import run_level_seed, MAIN_METHODS


def _mini(cfg):
    c = copy.deepcopy(cfg)
    c["model"]["hgb"]["max_iter"] = 15
    c["fleet"]["scarcity"] = [1.0, 0.25]
    c["uncertainty"]["enabled"] = False
    c["cost_experiment"]["levels"] = []
    c["dashboard_run"]["level"] = "none"
    return c


def test_run_produces_all_methods_and_is_deterministic(cfg, data, catalog):
    c = _mini(cfg)
    a = run_level_seed(c, data, catalog, "H0", 0)
    b = run_level_seed(c, data, catalog, "H0", 0)
    da, db = pd.concat(a["eval"]), pd.concat(b["eval"])
    for m in MAIN_METHODS:
        assert m in da and np.isfinite(da[m]).all()
        assert np.max(np.abs(da[m].to_numpy(float) - db[m].to_numpy(float))) < 1e-9
    assert not np.allclose(da["collab_sim"], da["independent"])          # collaboration actually changes predictions
    assert set(da["split"]) == {"val", "test"}
    for m in a["meta"]:
        W = np.array(m["W"]); assert np.allclose(W.sum(1), 1) and np.allclose(np.diag(W), 0)
        assert m["kappa"] in c["collab"]["kappa_grid"]


def test_scarcity_changes_only_target_site_models(cfg, data, catalog):
    c = _mini(cfg)
    o = run_level_seed(c, data, catalog, "H0", 0)
    d = pd.concat(o["eval"])
    full, scarce = d[d.scarcity == 1.0], d[d.scarcity == 0.25]
    non_t = ~full["is_target"].to_numpy()
    assert np.allclose(full["independent"].to_numpy()[non_t], scarce["independent"].to_numpy()[non_t])   # untouched sites identical
    assert not np.allclose(full["independent"].to_numpy()[~non_t], scarce["independent"].to_numpy()[~non_t])
