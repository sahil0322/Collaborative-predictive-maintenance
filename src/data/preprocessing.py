"""FR02: RUL derivation and train-only normalisation (per operating condition)."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from .loader import OPS, SENSORS


def add_rul(df: pd.DataFrame, cap: float | None = None) -> pd.DataFrame:
    """RUL_{i,t} = T_i - t, with T_i the engine's last cycle (only valid for run-to-failure data)."""
    out = df.copy()
    out["rul"] = out.groupby("engine_id")["cycle"].transform("max") - out["cycle"]
    if cap is not None:
        out["rul_capped"] = np.minimum(out["rul"], cap)
    return out


class Normalizer:
    """Per-(subset, operating condition) z-scoring. Everything is fitted on the rows passed to fit() only.

    Operating conditions are found with KMeans on the raw operating settings (FD002/FD004: 6 conditions).
    Sensors whose within-condition std is below `min_within_std` in every subset are dropped.
    """

    def __init__(self, condition_counts: dict[str, int], min_within_std: float = 0.01, seed: int = 0):
        self.condition_counts, self.min_within_std, self.seed = condition_counts, min_within_std, seed
        self.cond_models: dict = {}
        self.stats: dict = {}
        self.sensors: list[str] = []
        self.ops_mu = self.ops_sd = None

    def _cond(self, sub: str, g: pd.DataFrame) -> np.ndarray:
        km = self.cond_models[sub]
        return np.zeros(len(g), dtype=int) if km is None else km.predict(g[OPS].to_numpy())

    def fit(self, train_df: pd.DataFrame) -> "Normalizer":
        within = []
        for sub, g in train_df.groupby("subset"):
            k = self.condition_counts.get(sub, 1)
            km = KMeans(k, n_init=10, random_state=self.seed).fit(g[OPS].to_numpy()) if k > 1 else None
            self.cond_models[sub] = km
            lab = np.zeros(len(g), dtype=int) if km is None else km.labels_
            vals = g[SENSORS].to_numpy()
            mu = np.vstack([vals[lab == c].mean(0) for c in range(k)])
            sd = np.vstack([vals[lab == c].std(0) for c in range(k)])
            self.stats[sub] = (mu, sd)
            within.append(sd.mean(0))
        keep = np.max(np.vstack(within), axis=0) >= self.min_within_std
        self.sensors = [s for s, kk in zip(SENSORS, keep) if kk]
        o = train_df[OPS].to_numpy()
        self.ops_mu, self.ops_sd = o.mean(0), np.where(o.std(0) < 1e-12, 1.0, o.std(0))
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        zs = np.zeros((len(df), len(self.sensors)))
        idx = [SENSORS.index(s) for s in self.sensors]
        for sub in df["subset"].unique():
            if sub not in self.stats:
                raise ValueError(f"Normalizer was not fitted on subset {sub}")
            m = (df["subset"] == sub).to_numpy()
            g = df.loc[m]
            lab = self._cond(sub, g)
            mu, sd = self.stats[sub]
            sd = np.where(sd < 1e-8, 1.0, sd)
            zs[m] = (g[self.sensors].to_numpy() - mu[lab][:, idx]) / sd[lab][:, idx]
        for j, s in enumerate(self.sensors):
            out[f"z_{s}"] = zs[:, j]
        oz = (df[OPS].to_numpy() - self.ops_mu) / self.ops_sd
        for j in range(3):
            out[f"opz{j + 1}"] = oz[:, j]
        return out
