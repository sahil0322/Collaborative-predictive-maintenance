"""FR09: convert RUL predictions into priorities and suggested maintenance windows (demonstration thresholds)."""
from __future__ import annotations
import numpy as np
import pandas as pd
from .. import config as C


def priority_level(rul: float) -> str:
    r = max(float(rul), 0.0)
    for lo, hi, name in C.PRIORITY_BINS:
        if lo <= round(r) <= hi:
            return name
    return C.PRIORITY_BINS[-1][2]


def maintenance_window(rul: float, lead: int | None = None) -> tuple[int, int]:
    """Suggested window in cycles from now: [predicted RUL - lead, predicted RUL], never negative."""
    lead = C.WINDOW_LEAD_CYCLES if lead is None else lead
    r = max(int(round(rul)), 0)
    return max(r - lead, 0), r


def priority_table(df: pd.DataFrame, rul_col: str, id_col: str = "engine_id") -> pd.DataFrame:
    out = df.copy()
    out["priority"] = out[rul_col].map(priority_level)
    w = out[rul_col].map(maintenance_window)
    out["window_start"], out["window_end"] = w.map(lambda t: t[0]), w.map(lambda t: t[1])
    order = {name: i for i, (_, _, name) in enumerate(C.PRIORITY_BINS)}
    return out.sort_values([rul_col], kind="stable").assign(_o=lambda d: d["priority"].map(order)).sort_values(
        ["_o", rul_col], kind="stable").drop(columns="_o").reset_index(drop=True)
