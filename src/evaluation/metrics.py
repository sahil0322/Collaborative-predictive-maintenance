"""FR08 metrics. d = predicted RUL - true RUL; late predictions (d > 0) are penalised more by the C-MAPSS score."""
from __future__ import annotations
import numpy as np


def mae(y, p) -> float:
    return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(p, float))))


def rmse(y, p) -> float:
    return float(np.sqrt(np.mean((np.asarray(y, float) - np.asarray(p, float)) ** 2)))


def cmapss_score(y, p) -> float:
    d = np.asarray(p, float) - np.asarray(y, float)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0)))


def improvement_pct(mae_baseline: float, mae_new: float) -> float:
    """Positive means the new method has lower MAE than the baseline."""
    return 100.0 * (mae_baseline - mae_new) / mae_baseline


def interval_coverage(y, lo, hi) -> float:
    y = np.asarray(y, float)
    return float(np.mean((y >= np.minimum(lo, hi)) & (y <= np.maximum(lo, hi))))
