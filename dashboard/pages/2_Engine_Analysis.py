import plotly.graph_objects as go
import streamlit as st
from common import banner, require_results, load_dash, METHOD_LABEL, scarcity_label

banner("2. Engine Analysis", "Pick an engine: its sensor history and predicted remaining life over time from each method.")
require_results()
d = load_dash()
cy, meta = d["cycles"], d["meta"]
sc = st.sidebar.selectbox("Data scenario", sorted(cy["scarcity"].unique(), reverse=True), format_func=scarcity_label)
sites = sorted(cy["site"].unique())
site = st.sidebar.selectbox("Site", sites, format_func=lambda s: f"Site {s}")
engs = sorted(cy[(cy["scarcity"] == sc) & (cy["site"] == site)]["engine_id"].unique())
if not engs:
    st.warning("No engines for this site and scenario.")
    st.stop()
eng = st.sidebar.selectbox("Engine", engs)
g = cy[(cy["scarcity"] == sc) & (cy["engine_id"] == eng)].sort_values("cycle")
if g.empty:
    st.warning("Select an engine to continue.")
    st.stop()
last = g.iloc[-1]
c1, c2, c3 = st.columns(3)
c1.metric("Last observed cycle", int(last["cycle"]))
c2.metric("Official RUL at last cycle", f"{last['true_rul']:.0f}", help="Known only for evaluation; hidden from the models.")
c3.metric("Collaborative prediction", f"{last['collab_sim']:.0f}", delta=f"{last['collab_sim'] - last['true_rul']:+.0f} vs official", delta_color="off")
st.caption("Positive error overestimates remaining life; negative error underestimates it. Official RUL is uncapped.")
fig = go.Figure()
fig.add_scatter(x=g["cycle"], y=g["true_rul"].clip(upper=meta["cap"]), name=f"True RUL (capped at {meta['cap']})", line=dict(color="#888888", width=3, dash="dot"))
for m, col in (("independent", "#d95f02"), ("global", "#1b9e77"), ("collab_sim", "#7570b3")):
    fig.add_scatter(x=g["cycle"], y=g[m], name=METHOD_LABEL[m], line=dict(color=col))
fig.update_layout(title="Predicted RUL over time (each point uses history up to that cycle only)", xaxis_title="Cycle", yaxis_title="RUL (cycles)")
st.plotly_chart(fig, width="stretch")
sens = [c for c in g.columns if c.startswith("z_")]
pick = st.multiselect("Sensors to display (normalised per operating condition)", sens, default=sens[:4])
if not pick:
    st.info("Select at least one sensor to show its history.")
else:
    f2 = go.Figure()
    for s in pick:
        f2.add_scatter(x=g["cycle"], y=g[s], name=s.replace("z_", ""))
    f2.update_layout(title="Sensor history (z-scores)", xaxis_title="Cycle")
    st.plotly_chart(f2, width="stretch")
st.caption("Predictions are capped at the training RUL cap, so early-life values flatten at the cap by design.")
