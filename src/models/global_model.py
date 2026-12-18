"""FR06: one model trained on the pooled training engines of all sites."""
from __future__ import annotations
import time
import numpy as np


def site_onehot(sites: np.ndarray, K: int) -> np.ndarray:
    out = np.zeros((len(sites), K), dtype=np.float32)
    out[np.arange(len(sites)), sites] = 1.0
    return out


def fit_global(X, y, rows: np.ndarray, factory):
    t0 = time.perf_counter()
    m = factory().fit(X[rows], y[rows])
    return m, time.perf_counter() - t0


def fit_global_siteid(X, y, rows: np.ndarray, row_sites: np.ndarray, K: int, factory):
    """Strong baseline: pooled data plus a site-indicator feature."""
    t0 = time.perf_counter()
    Xa = np.hstack([X[rows], site_onehot(row_sites, K)])
    m = factory().fit(Xa, y[rows])
    return m, time.perf_counter() - t0
