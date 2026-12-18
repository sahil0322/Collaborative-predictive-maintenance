"""Build the feature matrix for one fleet. Normalisation is fitted on the fleet's training engines only."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
from .fleet import Fleet
from .preprocessing import Normalizer
from ..features.feature_engineering import build_features


@dataclass
class FleetData:
    X: np.ndarray
    names: list
    meta: pd.DataFrame            # engine_id, subset, cycle, role, rul (true; NaN where unknown)
    slices: dict                  # engine_id -> (start, end) row range
    sensors: list
    normalizer: Normalizer

    def rows(self, engines: list) -> np.ndarray:
        if not engines:
            return np.zeros(0, dtype=int)
        return np.concatenate([np.arange(*self.slices[e]) for e in engines])

    def last_row(self, eng: str) -> int:
        return self.slices[eng][1] - 1

    def row_at_cycle(self, eng: str, cycle: int) -> int:
        a, b = self.slices[eng]
        r = a + cycle - 1
        assert self.meta["cycle"].iat[r] == cycle
        return r


def prepare_fleet_data(data: dict, fleet: Fleet, cfg: dict) -> FleetData:
    fcfg = cfg["features"]
    train_df = pd.concat([data[s].train for s in fleet.subsets], ignore_index=True)
    test_df = pd.concat([data[s].test for s in fleet.subsets], ignore_index=True)
    fit_eng = {e for s in fleet.site_train for e in s}          # fleet training engines (pre-scarcity)
    val_eng = {e for s in fleet.site_val for e in s}
    test_eng = {e for s in fleet.site_test for e in s}
    norm = Normalizer(fcfg["condition_counts"], fcfg["min_within_std"], seed=fleet.seed)
    norm.fit(train_df[train_df["engine_id"].isin(fit_eng)])
    tr = train_df[train_df["engine_id"].isin(fit_eng | val_eng)].copy()
    tr["role"] = np.where(tr["engine_id"].isin(val_eng), "val", "train")
    tr["rul"] = tr.groupby("engine_id")["cycle"].transform("max") - tr["cycle"]
    te = test_df[test_df["engine_id"].isin(test_eng)].copy()
    te["role"] = "test"
    te["rul"] = np.nan
    last = te.groupby("engine_id")["cycle"].transform("max") == te["cycle"]
    off = pd.concat([data[s].test_rul for s in fleet.subsets])
    te.loc[last, "rul"] = te.loc[last, "engine_id"].map(off).to_numpy()
    allf = pd.concat([tr, te], ignore_index=True).sort_values(["engine_id", "cycle"]).reset_index(drop=True)
    allf = norm.transform(allf)
    X, names = build_features(allf, norm.sensors, fcfg["window"], fcfg["lag"])
    bounds = np.flatnonzero(np.r_[True, allf["engine_id"].to_numpy()[1:] != allf["engine_id"].to_numpy()[:-1], True])
    ids = allf["engine_id"].to_numpy()
    slices = {ids[a]: (int(a), int(b)) for a, b in zip(bounds[:-1], bounds[1:])}
    meta = allf[["engine_id", "subset", "cycle", "role", "rul"]].copy()
    return FleetData(X, names, meta, slices, norm.sensors, norm)
