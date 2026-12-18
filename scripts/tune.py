"""Choose the RUL cap and base-learner hyperparameters on VALIDATION engines only, then freeze them.

Writes configs/tuned.yaml. Test engines are never touched. Tuned with the global model (same learner for all methods).
"""
from __future__ import annotations
import sys, copy, time, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, yaml
from src.config import load_config, resolve, ROOT
from src.data.loader import load_all
from src.data.fleet import catalog_from_data, build_fleet
from src.data.pipeline import prepare_fleet_data
from src.evaluation.experiments import build_eval_table
from src.models.learners import make_regressor


def main():
    cfg = load_config(use_tuned=False)
    data = load_all(resolve(cfg, "raw"), cfg["data"]["subsets"])
    cat = catalog_from_data(data)
    tcfg = cfg["tuning"]
    prepared = []
    for seed in tcfg["seeds"]:
        fleet = build_fleet(cfg, cat, tcfg["level"], seed)
        fd = prepare_fleet_data(data, fleet, cfg)
        E = build_eval_table(fd, fleet, 125)
        E = E[E["split"] == "val"]
        rows = fd.rows([e for s in fleet.site_train for e in s])
        prepared.append((fd, E, rows))

    def val_mae(cap, hgb):
        c = copy.deepcopy(cfg); c["model"]["hgb"] = hgb
        errs = []
        for fd, E, rows in prepared:
            y = np.nan_to_num(np.minimum(fd.meta["rul"].to_numpy(), cap))
            m = make_regressor("hgb", c).fit(fd.X[rows], y[rows])
            errs.append(np.abs(m.predict(fd.X[E["row"].to_numpy()]) - E["y_true"].to_numpy()).mean())  # vs UNCAPPED truth
        return float(np.mean(errs))

    log = {"cap": {}, "hgb": {}}
    for cap in cfg["rul"]["cap_grid"]:
        log["cap"][cap] = val_mae(cap, cfg["model"]["hgb"]); print("cap", cap, round(log["cap"][cap], 3), flush=True)
    best_cap = min(log["cap"], key=log["cap"].get)
    for i, hp in enumerate(cfg["model"]["hgb_grid"]):
        log["hgb"][i] = val_mae(best_cap, hp); print("hgb", i, hp, round(log["hgb"][i], 3), flush=True)
    best_i = min(log["hgb"], key=log["hgb"].get)
    tuned = {"rul": {"cap": int(best_cap)}, "model": {"hgb": cfg["model"]["hgb_grid"][best_i]}}
    (ROOT / "configs" / "tuned.yaml").write_text("# Written by scripts/tune.py using validation engines only.\n" + yaml.safe_dump(tuned))
    out = resolve(cfg, "results") / "experiment_logs"; out.mkdir(parents=True, exist_ok=True)
    (out / "tuning_log.json").write_text(json.dumps({"validation_mae_uncapped": log, "chosen": tuned,
                                                    "seeds": tcfg["seeds"], "level": tcfg["level"]}, indent=2, default=str))
    print("chosen:", tuned)


if __name__ == "__main__":
    main()
