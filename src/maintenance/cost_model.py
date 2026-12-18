"""Section 10: explicit cost model and policy simulation. All costs are illustrative assumptions."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class CostParams:
    c_prev: float = 1.0
    c_fail: float = 10.0
    c_waste: float = 0.01
    c_down: float = 0.5
    down_fail: float = 10.0   # cycles of downtime after an unplanned failure
    down_prev: float = 1.0    # cycles of downtime for a planned replacement

    @classmethod
    def from_config(cls, cfg: dict, ratio: float | None = None) -> "CostParams":
        c = cfg["cost"]
        r = c["default_ratio"] if ratio is None else ratio
        return cls(c["c_prev"], c["c_prev"] * r, c["c_waste"], c["c_down"], c["downtime_fail_cycles"],
                   c["downtime_prev_cycles"])


def outcome_cost(T: int, replace_cycle: int | None, p: CostParams) -> tuple[float, str]:
    """C = N_prev*C_prev + N_fail*C_fail + C_waste*u + C_down*t_down for one engine failing at cycle T.
    A replacement at cycle c < T is preventive with u = T - c unused cycles; otherwise the engine fails."""
    if replace_cycle is not None and replace_cycle < T:
        u = T - replace_cycle
        return p.c_prev + p.c_waste * u + p.c_down * p.down_prev, "preventive"
    return p.c_fail + p.c_down * p.down_fail, "failure"


def predictive_trigger(pred_rul: np.ndarray, h: float, persistence: int = 1) -> int | None:
    """First cycle at which predicted RUL <= h for `persistence` consecutive cycles (uses history up to that cycle only).
    pred_rul[i] is the prediction made at cycle i + 1."""
    below = pred_rul <= h
    if persistence <= 1:
        hit = np.flatnonzero(below)
    else:
        run = np.convolve(below.astype(int), np.ones(persistence, dtype=int), mode="full")[: len(below)]
        hit = np.flatnonzero(run >= persistence)
    return int(hit[0]) + 1 if len(hit) else None


def run_to_failure(T: int, p: CostParams) -> tuple[float, str]:
    return outcome_cost(T, None, p)


def fixed_schedule(T: int, T_fix: int, p: CostParams) -> tuple[float, str]:
    return outcome_cost(T, T_fix, p)


def predictive(pred_rul: np.ndarray, T: int, h: float, p: CostParams, persistence: int = 1) -> tuple[float, str]:
    return outcome_cost(T, predictive_trigger(pred_rul, h, persistence), p)


def perfect_knowledge(T: int, p: CostParams) -> tuple[float, str]:
    """Replace at the last possible preventive moment (one cycle before failure): a lower bound on cost."""
    return outcome_cost(T, T - 1, p)
