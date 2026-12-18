"""Run the full experiment grid: levels x seeds x scarcity x methods. Resumable (one checkpoint per level/seed).

Usage: python scripts/run_experiments.py [--seeds 0 1] [--levels H1] [--merge-only]
"""
from __future__ import annotations
import argparse, json, platform, sys, time, hashlib
from datetime import datetime, timezone
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from src.config import load_config, resolve
from src.data.loader import load_all
from src.data.fleet import catalog_from_data
from src.evaluation.experiments import run_level_seed


def merge(results: Path):
    parts = results / "predictions" / "parts"
    for kind, name in (("eval", "eval_predictions"), ("cost", "cost_val_cycles"), ("dash", "dashboard_test_cycles")):
        fs = sorted(parts.glob(f"{kind}_*.parquet"))
        if fs:
            pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True).to_parquet(results / "predictions" / f"{name}.parquet")
    meta = []
    for f in sorted(parts.glob("meta_*.json")):
        meta += json.loads(f.read_text())
    (results / "experiment_logs" / "run_meta.json").write_text(json.dumps(meta))
    print(f"merged {len(meta)} runs")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--levels", nargs="*")
    ap.add_argument("--merge-only", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    cfg = load_config()
    results = resolve(cfg, "results")
    parts = results / "predictions" / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    (results / "experiment_logs").mkdir(parents=True, exist_ok=True)
    if a.merge_only:
        return merge(results)
    data = load_all(resolve(cfg, "raw"), cfg["data"]["subsets"])
    cat = catalog_from_data(data)
    import sklearn, numpy, pandas
    (results / "experiment_logs" / "provenance.json").write_text(json.dumps({
        "started_utc": datetime.now(timezone.utc).isoformat(), "python": platform.python_version(),
        "sklearn": sklearn.__version__, "numpy": numpy.__version__, "pandas": pandas.__version__,
        "config": cfg}, indent=2, default=str))
    t_all = time.perf_counter()
    for level in (a.levels or cfg["fleet"]["levels"]):
        for seed in (a.seeds if a.seeds is not None else cfg["seeds"]):
            tag = f"{level}_s{seed}"
            if (parts / f"meta_{tag}.json").exists() and not a.force:
                print("skip", tag); continue
            t0 = time.perf_counter()
            out = run_level_seed(cfg, data, cat, level, seed, save_dir=results / "experiment_logs" / "fleets")
            for kind in ("eval", "cost", "dash"):
                if out[kind]:
                    pd.concat(out[kind], ignore_index=True).to_parquet(parts / f"{kind}_{tag}.parquet")
            (parts / f"meta_{tag}.json").write_text(json.dumps(out["meta"]))   # written last = completion marker
            print(f"done {tag} in {time.perf_counter() - t0:.0f}s (total {time.perf_counter() - t_all:.0f}s)", flush=True)
    merge(results)


if __name__ == "__main__":
    main()
