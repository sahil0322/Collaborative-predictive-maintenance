"""Experiment 5: policy cost simulation on held-out validation engines (full run-to-failure trajectories).

Thresholds h (and fixed-schedule age T) are chosen with 2-fold cross-fitting over engines, so no engine is used both to
pick a threshold and to report its cost. Predictions at cycle t use history up to t only (trailing features).
"""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from src.config import load_config, resolve
from src.maintenance.cost_model import (CostParams, run_to_failure, fixed_schedule, predictive, perfect_knowledge,
                                        predictive_trigger, outcome_cost)

METHODS = ["independent", "global", "collab_sim"]


def main():
    cfg = load_config()
    res = resolve(cfg, "results")
    cc = cfg["cost"]
    df = pd.read_parquet(res / "predictions" / "cost_val_cycles.parquet")
    rows = []
    for (level, seed, frac), g in df.groupby(["level", "seed", "scarcity"]):
        eng = {e: x.sort_values("cycle") for e, x in g.groupby("engine_id")}
        ids = sorted(eng)
        rng = np.random.default_rng([int(seed), 7])
        perm = rng.permutation(len(ids))
        fold = {ids[i]: int(j % 2) for j, i in enumerate(perm)}
        T = {e: int(eng[e]["cycle"].max()) for e in ids}
        for ratio in cc["c_fail_ratios"]:
            p = CostParams.from_config(cfg, ratio)
            # candidate costs per engine for every threshold / schedule age
            pol = {}
            for m in METHODS:
                pol[m] = {h: {e: predictive(eng[e][m].to_numpy(), T[e], h, p, cc["persistence"]) for e in ids}
                          for h in cc["h_grid"]}
            fx = {Tf: {e: fixed_schedule(T[e], Tf, p) for e in ids} for Tf in cc["fixed_T_grid"]}
            for e in ids:
                other = [x for x in ids if fold[x] != fold[e]]
                site = int(eng[e]["site"].iloc[0])
                def add(name, cost, outcome, par):
                    rows.append((level, seed, frac, ratio, e, site, name, cost, outcome, par))
                add("run_to_failure", *run_to_failure(T[e], p), np.nan)
                add("perfect_knowledge", *perfect_knowledge(T[e], p), np.nan)
                bestT = min(cc["fixed_T_grid"], key=lambda t: (np.mean([fx[t][x][0] for x in other]), t))
                add("fixed_schedule", *fx[bestT][e], bestT)
                for m in METHODS:
                    bh = min(cc["h_grid"], key=lambda h: (np.mean([pol[m][h][x][0] for x in other]), h))
                    add(f"predictive_{m}", *pol[m][bh][e], bh)
        print("done", level, seed, frac, flush=True)
    out = pd.DataFrame(rows, columns=["level", "seed", "scarcity", "ratio", "engine_id", "site", "policy", "cost", "outcome", "param"])
    out.to_parquet(res / "metrics" / "cost_per_engine.parquet")
    print(out.groupby(["scarcity", "ratio", "policy"])["cost"].mean().round(3).unstack())


if __name__ == "__main__":
    main()
