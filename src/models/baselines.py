"""Sanity baselines and the cluster-sharing ablation (Section 8.5)."""
from __future__ import annotations
import numpy as np
from sklearn.cluster import AgglomerativeClustering


class ConstantModel:
    """Predicts the median training RUL; any real model must beat it."""
    def __init__(self, value: float):
        self.value = float(value)

    def predict(self, X):
        return np.full(len(X), self.value)


def cluster_sites(Rz: np.ndarray, n_clusters: int) -> np.ndarray:
    k = max(1, min(n_clusters, len(Rz)))
    if k == 1:
        return np.zeros(len(Rz), dtype=int)
    return AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(Rz)


def fit_cluster_models(X, y, kept_rows_per_site: list, labels: np.ndarray, factory) -> dict:
    models = {}
    for c in np.unique(labels):
        rows = np.concatenate([kept_rows_per_site[s] for s in np.flatnonzero(labels == c)])
        models[int(c)] = factory().fit(X[rows], y[rows])
    return models
