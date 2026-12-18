"""FR04: site representations and distances. Representations use training engines of the site only."""
from __future__ import annotations
import numpy as np


def engine_stats(fd, engines: list) -> dict:
    """Per-engine sufficient statistics over [sensor levels, operating settings]: n, sum, sum of squares, slopes."""
    names = fd.names
    ns = len(fd.sensors)
    cols = [names.index(f"cur_{s}") for s in fd.sensors] + [names.index(f"opz{j}") for j in (1, 2, 3)]
    out = {}
    for e in engines:
        a, b = fd.slices[e]
        v = fd.X[a:b][:, cols].astype(float)
        t = np.arange(b - a, dtype=float)
        tc = t - t.mean()
        slope = (tc[:, None] * (v[:, :ns] - v[:, :ns].mean(0))).sum(0) / (tc ** 2).sum()
        out[e] = (b - a, v.sum(0), (v ** 2).sum(0), slope)
    return out


def site_representation(stats: dict, engines: list) -> np.ndarray:
    """r_s = [mean, std of each normalised sensor and operating setting, mean per-engine sensor slope]."""
    n = sum(stats[e][0] for e in engines)
    s1 = sum(stats[e][1] for e in engines)
    s2 = sum(stats[e][2] for e in engines)
    mean = s1 / n
    std = np.sqrt(np.maximum(s2 / n - mean ** 2, 0.0))
    slope = np.mean([stats[e][3] for e in engines], axis=0)
    return np.concatenate([mean, std, slope])


def standardise(R: np.ndarray) -> np.ndarray:
    sd = R.std(0)
    return (R - R.mean(0)) / np.where(sd < 1e-12, 1.0, sd)


def distance_matrix(Rz: np.ndarray) -> np.ndarray:
    diff = Rz[:, None, :] - Rz[None, :, :]
    D = np.sqrt((diff ** 2).sum(-1))
    D = (D + D.T) / 2
    np.fill_diagonal(D, 0.0)
    return D


def median_sigma(D: np.ndarray) -> float:
    iu = np.triu_indices(len(D), k=1)
    return float(np.median(D[iu]))
