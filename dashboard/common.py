"""Shared helpers for the Streamlit dashboard. It only READS files in results/ and never trains a model."""
from __future__ import annotations
import json, sys
from pathlib import Path
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config as C  # noqa: E402

RES = ROOT / "results"
METHOD_LABEL = {"independent": "Independent", "global": "Global", "collab_sim": "Collaborative",
                "constant": "Constant (median)", "global_siteid": "Global + site ID", "global_linear": "Global (linear)",
                "cluster": "Cluster sharing", "collab_uniform": "Collab (uniform weights)"}
SIM_NOTE = "All data shown is **simulated** (NASA C-MAPSS turbofan engines grouped into artificial sites). Not industrial validation."


def banner(title: str, one_liner: str):
    st.set_page_config(page_title=title, layout="wide")
    st.title(title)
    st.caption(one_liner)
    st.info(SIM_NOTE)
    st.caption("Data-retention percentages are nominal settings. Actual training-engine counts reflect rounding and the minimum per site.")


def results_ready() -> bool:
    return (RES / "dashboard" / "engines_last.parquet").exists() and (RES / "metrics" / "results_table.csv").exists()


def require_results():
    if not results_ready():
        st.error("Results not found. Run `make reproduce` (or `python scripts/run_experiments.py` then "
                 "`python scripts/analyze_results.py` and `python scripts/build_dashboard_data.py`) first.")
        st.stop()


@st.cache_data(show_spinner=False)
def load_dash():
    d = RES / "dashboard"
    return {"engines": pd.read_parquet(d / "engines_last.parquet"), "cycles": pd.read_parquet(d / "engine_cycles.parquet"),
            "weights": pd.read_csv(d / "site_weights.csv"), "sites": pd.read_csv(d / "site_info.csv"),
            "meta": json.loads((d / "dashboard_meta.json").read_text())}


@st.cache_data(show_spinner=False)
def load_metric(name: str) -> pd.DataFrame:
    return pd.read_csv(RES / "metrics" / name)


def scarcity_label(f: float) -> str:
    return f"{f:.0%} nominal target-site data"
