"""Section 9.4: bootstrap CIs (resampling ENGINES), paired Wilcoxon test on per-engine errors, effect sizes."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import stats as sps


def _err(df: pd.DataFrame, method: str, mode: str) -> np.ndarray:
    truth = df["y_cap"] if mode == "capped" else df["y_true"]
    return df[method].to_numpy(dtype=float) - truth.to_numpy(dtype=float)


def _score(d: np.ndarray) -> np.ndarray:
    return np.where(d < 0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0)


def engine_sums(df: pd.DataFrame, method: str, mode: str = "capped") -> pd.DataFrame:
    e = _err(df, method, mode)
    t = pd.DataFrame({"engine_id": df["engine_id"].to_numpy(), "abs": np.abs(e), "sq": e ** 2, "score": _score(e), "n": 1.0})
    return t.groupby("engine_id", sort=True).sum()


def _ci(x: np.ndarray, level: float) -> tuple[float, float]:
    a = (1 - level) / 2
    return float(np.quantile(x, a)), float(np.quantile(x, 1 - a))


def bootstrap_summary(df: pd.DataFrame, method: str, mode: str = "capped", n_boot: int = 2000, level: float = 0.95,
                      seed: int = 0) -> dict:
    s = engine_sums(df, method, mode)
    G = len(s)
    if G == 0:
        return {}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, G, size=(n_boot, G))
    n, a, q, sc = (s[c].to_numpy() for c in ("n", "abs", "sq", "score"))
    N = n[idx].sum(1)
    mae, rmse, score = a[idx].sum(1) / N, np.sqrt(q[idx].sum(1) / N), sc[idx].sum(1) / N
    tot = n.sum()
    res = {"n_samples": int(tot), "n_engines": G, "MAE": a.sum() / tot, "RMSE": float(np.sqrt(q.sum() / tot)),
           "SCORE_mean": sc.sum() / tot}
    for k, v in (("MAE", mae), ("RMSE", rmse), ("SCORE_mean", score)):
        res[k + "_lo"], res[k + "_hi"] = _ci(v, level)
    return res


def paired_compare(df: pd.DataFrame, base: str, new: str, mode: str = "capped", n_boot: int = 2000,
                   level: float = 0.95, seed: int = 0) -> dict:
    """Positive diff / improvement means `new` has LOWER error than `base`."""
    sb, sn = engine_sums(df, base, mode), engine_sums(df, new, mode)
    G = len(sb)
    if G == 0:
        return {}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, G, size=(n_boot, G))
    n, A, B = sb["n"].to_numpy(), sb["abs"].to_numpy(), sn["abs"].to_numpy()
    N = n[idx].sum(1)
    mb, mn = A[idx].sum(1) / N, B[idx].sum(1) / N
    diff, imp = mb - mn, 100.0 * (mb - mn) / mb
    tot = n.sum()
    mae_b, mae_n = A.sum() / tot, B.sum() / tot
    pe_b, pe_n = A / n, B / n                       # per-engine mean absolute error (averaged over seeds)
    nz = np.abs(pe_b - pe_n) > 1e-12
    p = float(sps.wilcoxon(pe_b, pe_n).pvalue) if nz.sum() >= 5 else float("nan")
    res = {"base": base, "new": new, "n_engines": G, "n_samples": int(tot), "MAE_base": mae_b, "MAE_new": mae_n,
           "diff": mae_b - mae_n, "improvement_pct": 100.0 * (mae_b - mae_n) / mae_b, "wilcoxon_p": p}
    res["diff_lo"], res["diff_hi"] = _ci(diff, level)
    res["imp_lo"], res["imp_hi"] = _ci(imp, level)
    return res


def rule_supported(res: dict, min_improvement_pct: float = 5.0) -> bool:
    """Section 9.5: 95% interval of the paired MAE difference excludes zero (in favour of `new`) and improvement >= 5%."""
    return bool(res) and res["diff_lo"] > 0 and res["improvement_pct"] >= min_improvement_pct


def rule_worse(res: dict, min_improvement_pct: float = 5.0) -> bool:
    """Mirror image: `new` is significantly worse than `base` by at least the minimum margin."""
    return bool(res) and res["diff_hi"] < 0 and res["improvement_pct"] <= -min_improvement_pct


def improvement_difference(df: pd.DataFrame, base: str, new: str, frac_a: float, frac_b: float, mode: str = "capped",
                           n_boot: int = 2000, level: float = 0.95, seed: int = 0) -> dict:
    """Bootstrap (over engines) of improvement(frac_b) - improvement(frac_a), in percentage points (RQ3)."""
    parts = {}
    for f in (frac_a, frac_b):
        d = df[df["scarcity"] == f]
        parts[f] = (engine_sums(d, base, mode), engine_sums(d, new, mode))
    ids = sorted(set.intersection(*[set(s.index) for p in parts.values() for s in p]))
    G = len(ids)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, G, size=(n_boot, G))
    def imp(f, ix=None):
        sb, sn = parts[f]
        a, b, n = sb.loc[ids, "abs"].to_numpy(), sn.loc[ids, "abs"].to_numpy(), sb.loc[ids, "n"].to_numpy()
        if ix is None:
            return 100 * (a.sum() - b.sum()) / a.sum()
        return 100 * (a[ix].sum(1) - b[ix].sum(1)) / a[ix].sum(1)
    pt = imp(frac_b) - imp(frac_a)
    bt = imp(frac_b, idx) - imp(frac_a, idx)
    lo, hi = _ci(bt, level)
    return {"imp_a": imp(frac_a), "imp_b": imp(frac_b), "diff_pp": pt, "lo": lo, "hi": hi, "n_engines": G}


def stratified_rank_corr(x: np.ndarray, y: np.ndarray, strata: np.ndarray) -> float:
    """Spearman-type correlation computed within strata (ranks centred per stratum), pooled."""
    rx, ry = np.zeros(len(x)), np.zeros(len(y))
    for s in np.unique(strata):
        m = strata == s
        if m.sum() < 3:
            continue
        a, b = sps.rankdata(x[m]), sps.rankdata(y[m])
        rx[m], ry[m] = a - a.mean(), b - b.mean()
    den = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / den) if den > 0 else float("nan")


def cluster_bootstrap_corr(x, y, strata, clusters, n_boot=2000, level=0.95, seed=0) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    cl = np.unique(clusters)
    members = {c: np.flatnonzero(clusters == c) for c in cl}
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(cl, size=len(cl), replace=True)
        ix = np.concatenate([members[c] for c in pick])
        r = stratified_rank_corr(x[ix], y[ix], strata[ix])
        if not np.isnan(r):
            vals.append(r)
    lo, hi = _ci(np.array(vals), level)
    return stratified_rank_corr(x, y, strata), lo, hi
