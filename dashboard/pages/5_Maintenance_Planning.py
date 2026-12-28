import plotly.express as px
import streamlit as st
from common import banner, require_results, load_dash, load_metric, METHOD_LABEL, scarcity_label, RES
from src import config as C

banner("5. Maintenance Planning", "Engine priorities, suggested windows, and the illustrative cost of different maintenance policies.")
require_results()
d = load_dash()
e = d["engines"]
sc = st.sidebar.selectbox("Data scenario", sorted(e["scarcity"].unique(), reverse=True), format_func=scarcity_label)
sites = sorted(e["site"].unique())
site = st.sidebar.selectbox("Site", ["All sites"] + sites, format_func=lambda s: s if s == "All sites" else f"Site {s}")
g = e[e["scarcity"] == sc]
if site != "All sites":
    g = g[g["site"] == site]
if g.empty:
    st.warning("No engines for this selection.")
    st.stop()
st.subheader("Priority list (collaborative model)")
st.caption("Priority levels from predicted RUL: Critical 0-20, High 21-50, Medium 51-100, Low >100 cycles (configurable demonstration thresholds, not safety limits).")
t = g.rename(columns={"collab_sim": "predicted_RUL"})[["engine_id", "site", "predicted_RUL", "priority", "window_start", "window_end"]].copy()
t["predicted_RUL"] = t["predicted_RUL"].round(0)
st.dataframe(t.sort_values("predicted_RUL").head(50), width="stretch", hide_index=True)
st.subheader("Policy cost comparison (illustrative)")
cs = RES / "metrics" / "cost_summary_by_scarcity.csv"
if not cs.exists():
    st.info("Cost experiment results not found; run scripts/run_cost_experiment.py.")
    st.stop()
cost = load_metric("cost_summary_by_scarcity.csv")
cc = d["meta"]["cost"]
ratio = st.sidebar.selectbox("Failure : planned cost ratio", cc["c_fail_ratios"], index=cc["c_fail_ratios"].index(cc["default_ratio"]))
avail = sorted(cost["scarcity"].unique(), reverse=True)
sc2 = st.sidebar.selectbox("Cost scenario (nominal data kept)", avail, format_func=lambda f: f"{f:.0%}")
x = cost[(cost["scarcity"] == sc2) & (cost["ratio"] == ratio)].drop(columns=["scarcity", "ratio"]).T.reset_index()
x.columns = ["policy", "mean cost per engine"]
st.plotly_chart(px.bar(x, x="policy", y="mean cost per engine", title=f"Mean cost per engine, ratio {ratio}:1 ({sc2:.0%} nominal data)"), width="stretch")
st.caption("Policies were simulated on held-out validation engines with full run-to-failure histories; thresholds were chosen with "
           "cross-fitting. These validation engines also inform collaboration tuning, so this is not independent test evidence. Costs use invented parameters and are NOT measured savings.")
st.markdown(f"**Cost assumptions:** planned replacement = {cc['c_prev']}, failure = ratio × planned, unused life = {cc['c_waste']} per cycle, "
            f"downtime = {cc['c_down']} per cycle ({cc['downtime_fail_cycles']} cycles after failure, {cc['downtime_prev_cycles']} for planned).")
