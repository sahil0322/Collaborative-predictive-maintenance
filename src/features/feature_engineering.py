"""Trailing-window features only: no future cycle ever influences a feature at time t (FR02, Section 16)."""
from __future__ import annotations
import numpy as np
import pandas as pd


def feature_names(sensors: list[str]) -> list[str]:
    names = []
    for kind in ("cur", "mean", "std", "lag", "slope"):
        names += [f"{kind}_{s}" for s in sensors]
    return names + ["opz1", "opz2", "opz3", "cycle"]


def _engine_features(a: np.ndarray, window: int, lag: int) -> np.ndarray:
    n, d = a.shape
    t = np.arange(n)
    lo = np.maximum(0, t - window + 1)
    cnt = (t - lo + 1)[:, None].astype(float)
    pad = lambda m: np.vstack([np.zeros((1, m.shape[1])), np.cumsum(m, 0)])  # noqa: E731
    c1, c2 = pad(a), pad(a * a)
    tt = t[:, None].astype(float)
    ct, ctt, ctx = pad(tt), pad(tt * tt), pad(tt * a)
    s1 = c1[t + 1] - c1[lo]
    mean = s1 / cnt
    var = np.maximum((c2[t + 1] - c2[lo]) / cnt - mean ** 2, 0.0)
    St, Stt, Stx = (ct[t + 1] - ct[lo]), (ctt[t + 1] - ctt[lo]), (ctx[t + 1] - ctx[lo])
    den = cnt * Stt - St ** 2
    slope = np.where(den > 1e-9, (cnt * Stx - St * s1) / np.where(den > 1e-9, den, 1.0), 0.0)
    lagv = a[np.maximum(t - lag, 0)]
    return np.hstack([a, mean, np.sqrt(var), lagv, slope])


def build_features(df: pd.DataFrame, sensors: list[str], window: int = 10, lag: int = 5) -> tuple[np.ndarray, list[str]]:
    """df must be sorted by (engine_id, cycle) and contain z_<sensor>, opz1..3, cycle."""
    eng = df["engine_id"].to_numpy()
    cyc = df["cycle"].to_numpy()
    same = eng[1:] == eng[:-1]
    if (np.diff(cyc)[same] <= 0).any():
        raise ValueError("Rows must be sorted by engine_id then cycle")
    Z = df[[f"z_{s}" for s in sensors]].to_numpy(dtype=float)
    bounds = np.flatnonzero(np.r_[True, eng[1:] != eng[:-1], True])
    parts = [_engine_features(Z[a:b], window, lag) for a, b in zip(bounds[:-1], bounds[1:])]
    sens = np.vstack(parts)
    X = np.hstack([sens, df[["opz1", "opz2", "opz3"]].to_numpy(dtype=float), cyc[:, None].astype(float)])
    return X.astype(np.float32), feature_names(sensors)
