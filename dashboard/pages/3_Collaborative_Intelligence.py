import plotly.express as px
import streamlit as st
from common import banner, require_results, load_dash, load_metric, scarcity_label

banner("3. Collaborative Intelligence", "Which sites a site borrows from, how much it trusts itself, and whether borrowing helped.")
require_results()
d = load_dash()
W, S = d["weights"], d["sites"]
sc = st.sidebar.selectbox("Data scenario", sorted(S["scarcity"].unique(), reverse=True), format_func=scarcity_label)
site = st.sidebar.selectbox("Site", sorted(S["site"].unique()), format_func=lambda s: f"Site {s}")
w = W[(W["scarcity"] == sc) & (W["site"] == site) & (W["donor"] != site)]
s = S[(S["scarcity"] == sc) & (S["site"] == site)].iloc[0]
if w.empty:
    st.warning("No collaboration weights for this selection.")
    st.stop()
c1, c2, c3 = st.columns(3)
c1.metric("Training engines at this site", int(s["n_train_engines"]))
c2.metric("Self-trust α", f"{s['alpha']:.2f}", help="α = n/(n+κ). Low α means the site leans on other sites' models.")
c3.metric("Selected κ", f"{s['kappa']:.0f}", help="Chosen on validation engines only.")
left, right = st.columns(2)
w = w.assign(donor=w["donor"].astype(str))
left.plotly_chart(px.bar(w, x="donor", y="weight", title=f"Collaboration weights w(site {site}, k)", hover_data=["distance"],
                         labels={"donor": "Donor site"}), width="stretch")
sm = S[S["scarcity"] == sc].assign(group=lambda x: "cluster " + x["cluster"].astype(str), label=lambda x: "S" + x["site"].astype(str))
right.plotly_chart(px.scatter(sm, x="pc1", y="pc2", color="group", text="label", size_max=14, title="Site similarity map (PCA of site representations)"
                              ).update_traces(textposition="top center", marker_size=12), width="stretch")
st.subheader("Independent vs collaborative performance")
t = load_metric("results_table.csv")
level = d["meta"]["level"]
sel = t[(t["level"] == level) & (t["scarcity"] == sc) & (t["target_mode"] == "capped") & (t["split"] == "test") &
        (t["group"] == f"site{site}") & (t["method"].isin(["independent", "global", "collab_sim"]))]
if sel.empty:
    st.info("No test engines at this site in the demo level.")
else:
    st.dataframe(sel[["method", "MAE", "MAE_lo", "MAE_hi", "RMSE", "n_engines"]].round(2), width="stretch", hide_index=True)
    st.caption("MAE in cycles with 95% bootstrap interval across repeated random fleets. Few engines per site means wide intervals.")
st.subheader("Does similarity matter? Uniform vs similarity weights (target sites)")
u = load_metric("exp4_uniform_vs_similarity.csv")
u = u[u["level"] == level][["scarcity", "MAE_base", "MAE_new", "improvement_pct", "imp_lo", "imp_hi"]].rename(
    columns={"MAE_base": "MAE uniform", "MAE_new": "MAE similarity", "improvement_pct": "improvement %"})
st.dataframe(u.round(2), width="stretch", hide_index=True)
