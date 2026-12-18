import streamlit as st
from common import banner, require_results, load_dash, load_metric, RES

banner("Collaborative Intelligence for Predictive Maintenance",
       "Home: what this prototype does and how to read it. Use the pages in the sidebar.")
require_results()
d = load_dash()
e = d["engines"]
c1, c2, c3 = st.columns(3)
c1.metric("Sites", e["site"].nunique())
c2.metric("Test engines in demo run", e[e["scarcity"] == 1.0]["engine_id"].nunique())
c3.metric("Demo run", f"{d['meta']['level']}, seed {d['meta']['seed']}")
st.markdown("""
**What is being tested.** Can a site with little run-to-failure history predict Remaining Useful Life (RUL) better by
borrowing selectively from similar sites, compared with learning alone (*independent*) or pooling everything (*global*)?

**Pages.** Fleet Overview · Engine Analysis · Collaborative Intelligence · Model Comparison · Maintenance Planning.

**How to read results.** Errors are in operating cycles (lower is better). Intervals are 95% bootstrap intervals over
engines. A finding that collaboration does *not* help in some conditions is a valid result and is reported as such.
Costs are illustrative assumptions, never measured savings. Scarcity reduces model-training data after shared calibration on the full training fleet. This is a central simulation, not a privacy-preserving or federated deployment.
""")
hyp = load_metric("hypotheses.csv")
st.subheader("Hypothesis outcomes")
for row in hyp.itertuples():
    with st.expander(f"{row.id} — {row.outcome}"):
        st.write(row.hypothesis)

st.caption("RQ3–RQ6 rules were defined after one preliminary seed-0 run and then held fixed.")
