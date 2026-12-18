"""FR07 / Section 8.4: similarity-weighted collaboration between site models.

yhat_collab(x in site s) = alpha_s * f_s(x) + (1 - alpha_s) * sum_{k != s} w_sk * f_k(x)
Only trained models are shared (f_k applied to site s's features), never raw data or other sites' labels.
"""
from __future__ import annotations
import numpy as np


def softmax_weights(D: np.ndarray, sigma: float) -> np.ndarray:
    """w_sk = exp(-d^2 / 2 sigma^2) / sum_{m != s} exp(-d(s,m)^2 / 2 sigma^2); rows sum to 1, zero diagonal."""
    K = len(D)
    W = np.zeros((K, K))
    if K < 2:
        return W
    if sigma <= 1e-12:
        return uniform_weights(K)
    for s in range(K):
        logit = -(D[s] ** 2) / (2.0 * sigma ** 2)
        logit[s] = -np.inf
        logit = logit - logit[np.isfinite(logit)].max()
        w = np.exp(logit)
        W[s] = w / w.sum()
    return W


def uniform_weights(K: int) -> np.ndarray:
    W = np.full((K, K), 1.0 / max(K - 1, 1))
    np.fill_diagonal(W, 0.0)
    return W


def alpha_from_size(n_engines, kappa: float) -> np.ndarray:
    """alpha_s = n_s / (n_s + kappa): data-poor sites lean on others."""
    n = np.asarray(n_engines, dtype=float)
    return n / (n + kappa)


def combine(P: np.ndarray, sites: np.ndarray, W: np.ndarray, alpha) -> np.ndarray:
    """P[i, k] = f_k(x_i). `alpha` is a scalar or per-site vector."""
    a = np.asarray(alpha, dtype=float)
    a = a[sites] if a.ndim else a
    own = P[np.arange(len(P)), sites]
    shared = (P * W[sites]).sum(1)   # W[s, s] = 0, so a site's own model is excluded from the shared sum
    return a * own + (1.0 - a) * shared


def tune_kappa(P_val, sites_val, y_val, W, n_eng, kappa_grid) -> tuple[float, dict]:
    scores = {k: float(np.mean(np.abs(combine(P_val, sites_val, W, alpha_from_size(n_eng, k)) - y_val)))
              for k in kappa_grid}
    best = min(scores, key=lambda k: (scores[k], k))
    return best, scores
