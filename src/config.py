"""Configuration loading. Experiment settings come from YAML; priority thresholds are demo settings kept here."""
from __future__ import annotations
import copy
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]

# Demonstration priority thresholds (predicted RUL in cycles). NOT universal safety limits.
PRIORITY_BINS = [(0, 20, "Critical"), (21, 50, "High"), (51, 100, "Medium"), (101, float("inf"), "Low")]
PRIORITY_COLORS = {"Critical": "#d62728", "High": "#ff7f0e", "Medium": "#e6c200", "Low": "#2ca02c"}
# Suggested maintenance window: start this many cycles before the predicted end of life.
WINDOW_LEAD_CYCLES = 15


def _merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def load_config(path: str | Path | None = None, overrides: dict | None = None, use_tuned: bool = True) -> dict:
    base = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text())
    if path:
        base = _merge(base, yaml.safe_load(Path(path).read_text()))
    tuned = ROOT / "configs" / "tuned.yaml"
    if use_tuned and tuned.exists():
        base = _merge(base, yaml.safe_load(tuned.read_text()) or {})
    if overrides:
        base = _merge(base, overrides)
    return base


def resolve(cfg: dict, key: str) -> Path:
    p = Path(cfg["paths"][key])
    return p if p.is_absolute() else ROOT / p
