import plotly.express as px
import streamlit as st
from common import banner, require_results, load_metric, METHOD_LABEL

banner("4. Model Comparison", "Error by method, how it changes as data shrinks or sites differ, and the verdict on each hypothesis.")
require_results()
t = load_metric("results_table.csv")
levels = sorted(t["level"].unique())
level = st.sidebar.selectbox("Heterogeneity level", levels, index=levels.index("H1") if "H1" in levels else 0,
                             help="H0 near-identical sites, H1 moderate mix, H2 sites of different engine types.")
grp = st.sidebar.selectbox("Sites evaluated", ["ALL", "TARGETS"], index=1)
mode = st.sidebar.selectbox("RUL target", ["capped", "uncapped"])
base = t[(t["level"] == level) & (t["group"] == grp) & (t["target_mode"] == mode) & (t["split"] == "test")]
main = ["constant", "independent", "global", "global_siteid", "global_linear", "cluster", "collab_uniform", "collab_sim"]
base = base[base["method"].isin(main)].copy()
base["Method"] = base["method"].map(METHOD_LABEL)
if base.empty:
    st.warning("No results for this selection.")
    st.stop()
sc = st.sidebar.selectbox("Nominal data kept", sorted(base["scarcity"].unique(), reverse=True), format_func=lambda f: f"{f:.0%}")
one = base[base["scarcity"] == sc]
st.subheader("Error by method")
st.caption("MAE: average absolute error in cycles. RMSE punishes big misses. C-MAPSS score punishes late predictions more than early ones "
           "(shown per engine). Bars show 95% bootstrap intervals.")
c1, c2 = st.columns([2, 1])
c1.plotly_chart(px.bar(one, x="Method", y="MAE", error_y=one["MAE_hi"] - one["MAE"], error_y_minus=one["MAE"] - one["MAE_lo"]), width="stretch")
c2.dataframe(one[["Method", "MAE", "RMSE", "SCORE_mean"]].round(2), hide_index=True, width="stretch")
st.subheader("Scarcity curves")
curve = base[base["method"].isin(["independent", "global", "cluster", "collab_uniform", "collab_sim"])]
fig = px.line(curve.sort_values("scarcity"), x="scarcity", y="MAE", color="Method", markers=True, log_x=True,
              labels={"scarcity": "Nominal share of target-site training data"})
fig.update_xaxes(tickmode="array", tickvals=sorted(curve["scarcity"].unique()), tickformat=".0%")
st.plotly_chart(fig, width="stretch")
st.subheader("Hypothesis outcomes")
h = load_metric("hypotheses.csv")
for row in h.itertuples():
    with st.expander(f"{row.id} — {row.outcome}"):
        st.write(row.hypothesis)
        st.write(row.evidence)
st.caption("The PRD sets the general comparison rule. The specific RQ3–RQ6 rules were defined after one preliminary seed-0 run and then held fixed.")
cov = load_metric("uncertainty_coverage.csv")
st.subheader("Uncertainty: nominal 80% interval coverage (H1)")
st.dataframe(cov[(cov["truth"] == "capped") & (cov["group"] == "targets")].round(3), width="stretch", hide_index=True)
st.caption("These intervals are uncalibrated. Coverage below 0.80 indicates undercoverage; marginal coverage alone does not establish calibration. Do not use these bounds for safety decisions.")
