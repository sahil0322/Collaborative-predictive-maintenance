"""FR05: one model per site, trained on its own engines only."""
from __future__ import annotations
import time
import numpy as np


def fit_independent(X, y, rows_per_site: list, factory, cache: dict | None = None, keys: list | None = None):
    """Returns (models, seconds). `cache` reuses a model when a site's data did not change."""
    models, t0 = [], time.perf_counter()
    for s, rows in enumerate(rows_per_site):
        key = None if cache is None else (s, keys[s])
        if key is not None and key in cache:
            models.append(cache[key])
            continue
        m = factory().fit(X[rows], y[rows])
        if key is not None:
            cache[key] = m
        models.append(m)
    return models, time.perf_counter() - t0
