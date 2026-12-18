import numpy as np
from src.models.learners import make_regressor
from src.data.pipeline import prepare_fleet_data
from src.evaluation.experiments import build_eval_table


def _small(cfg):
    c = dict(cfg); c["model"] = dict(cfg["model"]); c["model"]["hgb"] = dict(cfg["model"]["hgb"], max_iter=20)
    return c


def test_model_outputs_valid_and_repeatable(cfg, data, fleet_h1):
    c = _small(cfg)
    fd = prepare_fleet_data(data, fleet_h1, c)
    tr = fd.rows(fleet_h1.site_train[0])
    y = np.minimum(np.nan_to_num(fd.meta["rul"].to_numpy()), 125)
    E = build_eval_table(fd, fleet_h1, 125)
    Xe = fd.X[E["row"].to_numpy()]
    p1 = make_regressor("hgb", c).fit(fd.X[tr], y[tr]).predict(Xe)
    p2 = make_regressor("hgb", c).fit(fd.X[tr], y[tr]).predict(Xe)
    assert len(p1) == len(E) and np.isfinite(p1).all()
    assert np.max(np.abs(p1 - p2)) < 1e-9        # same seed + data => identical predictions
    ev = set(E["engine_id"]); assert ev.isdisjoint({e for s in fleet_h1.site_train for e in s})   # unseen engines only


def test_eval_table_uses_official_last_cycle_rul(cfg, data, fleet_h1):
    fd = prepare_fleet_data(data, fleet_h1, cfg)
    E = build_eval_table(fd, fleet_h1, 125)
    t = E[E["split"] == "test"]
    off = {**data["FD001"].test_rul.to_dict(), **data["FD002"].test_rul.to_dict()}
    assert all(abs(r.y_true - off[r.engine_id]) < 1e-9 for r in t.itertuples())
    assert (E["y_cap"] <= 125).all()
