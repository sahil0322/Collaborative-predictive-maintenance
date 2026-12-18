"""Base learners shared by every method, so differences come from how information is shared."""
from __future__ import annotations
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression


def make_regressor(kind: str, cfg: dict, quantile: float | None = None):
    seed = cfg["model"]["random_state"]
    if kind == "hgb":
        p = dict(cfg["model"]["hgb"])
        if quantile is not None:
            return HistGradientBoostingRegressor(loss="quantile", quantile=quantile, early_stopping=False,
                                                 random_state=seed, **p)
        return HistGradientBoostingRegressor(early_stopping=False, random_state=seed, **p)
    if kind == "linear":
        return LinearRegression()
    raise ValueError(f"Unknown learner {kind}")
