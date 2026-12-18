"""Pre-compute everything the Streamlit dashboard needs, so the dashboard never trains or computes experiments."""
from __future__ import annotations
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from sklearn.decomposition import PCA
from src.config import load_config, resolve
from src.maintenance.decision_engine import priority_table
from src.similarity.site_similarity import standardise

METHODS = ["independent", "global", "collab_sim"]


def main():
    cfg = load_config()
    res = resolve(cfg, "results")
    out = res / "dashboard"
    out.mkdir(parents=True, exist_ok=True)
    cyc = pd.read_parquet(res / "predictions" / "dashboard_test_cycles.parquet")
    meta = json.loads((res / "experiment_logs" / "run_meta.json").read_text())
    dr = cfg["dashboard_run"]
    # official RUL is known at each test engine's last cycle; the whole true trajectory follows from it
    last = cyc.groupby(["scarcity", "engine_id"])["cycle"].transform("max") == cyc["cycle"]
    off = cyc.loc[last, ["scarcity", "engine_id", "rul"]].rename(columns={"rul": "rul_last"})
    cyc = cyc.drop(columns="rul").merge(off, on=["scarcity", "engine_id"])
    cyc["last_cycle"] = cyc.groupby(["scarcity", "engine_id"])["cycle"].transform("max")
    cyc["true_rul"] = cyc["rul_last"] + (cyc["last_cycle"] - cyc["cycle"])
    cyc["is_target"] = cyc["site"].isin(cfg["fleet"]["target_sites"])
    cyc.to_parquet(out / "engine_cycles.parquet")
    lastrows = cyc[cyc["cycle"] == cyc["last_cycle"]].copy()
    parts = []
    for fr, g in lastrows.groupby("scarcity"):
        t = priority_table(g, "collab_sim")
        for m in ("independent", "global"):
            t[f"priority_{m}"] = t[m].map(lambda r: priority_table(pd.DataFrame({"x": [r]}), "x")["priority"].iloc[0])
        parts.append(t)
    pd.concat(parts).drop(columns=[c for c in lastrows.columns if c.startswith("z_")]).to_parquet(out / "engines_last.parquet")
    # sites: weights, distances, clusters, PCA map
    rows_w, rows_s = [], []
    for m in meta:
        if (m["level"], m["seed"]) != (dr["level"], dr["seed"]) or m["scarcity"] not in dr["scarcity"]:
            continue
        D, W, R = np.array(m["D"]), np.array(m["W"]), np.array(m["R"])
        K = len(D)
        for s in range(K):
            for k in range(K):
                rows_w.append({"scarcity": m["scarcity"], "site": s, "donor": k, "weight": W[s, k], "distance": D[s, k]})
        xy = PCA(2, random_state=0).fit_transform(standardise(R))
        for s in range(K):
            rows_s.append({"scarcity": m["scarcity"], "site": s, "n_train_engines": m["n_engines"][s], "alpha": m["alpha"][s],
                           "cluster": m["clusters"][s], "pc1": xy[s, 0], "pc2": xy[s, 1], "kappa": m["kappa"], "sigma": m["sigma"],
                           "is_target": s in m["targets"]})
    pd.DataFrame(rows_w).to_csv(out / "site_weights.csv", index=False)
    pd.DataFrame(rows_s).to_csv(out / "site_info.csv", index=False)
    (out / "dashboard_meta.json").write_text(json.dumps({"level": dr["level"], "seed": dr["seed"], "cap": cfg["rul"]["cap"],
                                                         "scarcity": dr["scarcity"], "sensors": meta[0]["sensors"],
                                                         "cost": cfg["cost"]}))
    print("dashboard data written to", out)


if __name__ == "__main__":
    main()
