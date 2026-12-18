import plotly.express as px
import streamlit as st
from common import banner, require_results, load_dash, METHOD_LABEL, scarcity_label
from src import config as C
from src.maintenance.decision_engine import maintenance_window

banner("1. Fleet Overview", "Which engines need attention, how healthy the fleet is, and a priority table you can filter by site.")
require_results()
d = load_dash()
e = d["engines"]
sc = st.sidebar.selectbox("Data scenario", sorted(e["scarcity"].unique(), reverse=True), format_func=scarcity_label)
m = st.sidebar.selectbox("Prediction method", ["collab_sim", "independent", "global"], format_func=METHOD_LABEL.get)
sites = sorted(e["site"].unique())
chosen = st.sidebar.multiselect("Sites", sites, default=sites, format_func=lambda s: f"Site {s}")
g = e[(e["scarcity"] == sc) & (e["site"].isin(chosen))].copy()
if g.empty:
    st.warning("No engines match the current selection. Choose at least one site.")
    st.stop()
g["priority"] = g[f"priority_{m}"] if m != "collab_sim" else g["priority"]
windows = g[m].map(maintenance_window)
g["window_start"] = windows.map(lambda w: w[0])
g["window_end"] = windows.map(lambda w: w[1])
c1, c2, c3, c4 = st.columns(4)
c1.metric("Sites", g["site"].nunique(), help="Simulated groups of engines acting as one learning participant.")
c2.metric("Engines", len(g))
c3.metric("Average predicted RUL", f"{g[m].mean():.0f} cycles", help="Mean predicted remaining cycles at each engine's last observed cycle.")
c4.metric("Critical engines", int((g["priority"] == "Critical").sum()), help="Predicted RUL of 0-20 cycles (demonstration threshold).")
order = [n for _, _, n in C.PRIORITY_BINS]
left, right = st.columns(2)
fig = px.histogram(g, x=m, color="priority", nbins=30, category_orders={"priority": order}, color_discrete_map=C.PRIORITY_COLORS,
                   labels={m: "Predicted RUL (cycles)"}, title="Health distribution")
left.plotly_chart(fig, width="stretch")
cnt = g.groupby(["site", "priority"]).size().reset_index(name="engines")
right.plotly_chart(px.bar(cnt, x="site", y="engines", color="priority", category_orders={"priority": order},
                          color_discrete_map=C.PRIORITY_COLORS, title="Priority mix by site"), width="stretch")
st.subheader("Engine priority table")
st.caption("Sorted by urgency. Window = suggested cycles from now to schedule maintenance (demonstration setting).")
tab = g.rename(columns={m: "predicted_RUL"})[["engine_id", "site", "predicted_RUL", "priority", "window_start", "window_end"]]
tab["predicted_RUL"] = tab["predicted_RUL"].round(0)
st.dataframe(tab.sort_values("predicted_RUL"), width="stretch", hide_index=True)
