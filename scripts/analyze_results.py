"""Turn saved predictions into metrics tables, hypothesis outcomes and report figures (no model training)."""
from __future__ import annotations
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.config import load_config, resolve
from src.evaluation.statistics import bootstrap_summary, paired_compare, rule_supported
from src.evaluation.hypotheses import evaluate_hypotheses, sel
from src.evaluation.metrics import interval_coverage

MAIN = ["constant", "independent", "global", "global_siteid", "global_linear", "cluster", "collab_uniform", "collab_sim"]
LABEL = {"constant": "Constant (median)", "independent": "Independent", "global": "Global", "global_siteid": "Global + site ID",
         "global_linear": "Global (linear)", "cluster": "Cluster sharing", "collab_uniform": "Collab (uniform w)",
         "collab_sim": "Collab (similarity w)"}
COL = {"independent": "#d95f02", "global": "#1b9e77", "collab_sim": "#7570b3", "collab_uniform": "#a6a1d6", "cluster": "#e7298a",
       "global_siteid": "#66a61e", "constant": "#999999", "global_linear": "#bbbb77"}


def results_table(df, cfg, split, methods, groups_for_methods, nb):
    rows = []
    for (lv, fr), g in df[df["split"] == split].groupby(["level", "scarcity"]):
        for grp, gd in [("ALL", g), ("TARGETS", g[g["is_target"]])] + [(f"site{s}", g[g["site"] == s]) for s in sorted(g["site"].unique())]:
            if grp.startswith("site") and False:
                continue
            for mode in ("capped", "uncapped"):
                for m in methods:
                    if m not in g or g[m].isna().all():
                        continue
                    if not (m in MAIN or grp in ("ALL", "TARGETS")):
                        continue
                    if len(gd) == 0:
                        continue
                    r = bootstrap_summary(gd, m, mode, nb)
                    rows.append({"split": split, "level": lv, "scarcity": fr, "group": grp, "target_mode": mode, "method": m, **r})
    return pd.DataFrame(rows)


def main():
    cfg = load_config()
    res = resolve(cfg, "results")
    met, fig = res / "metrics", res / "figures"
    met.mkdir(exist_ok=True, parents=True); fig.mkdir(exist_ok=True, parents=True)
    nb = cfg["stats"]["n_boot"]
    df = pd.read_parquet(res / "predictions" / "eval_predictions.parquet")
    meta = json.loads((res / "experiment_logs" / "run_meta.json").read_text())
    variants = [c for c in df.columns if c.startswith("collab_") and c not in MAIN and not c.endswith(("_lo", "_hi"))]
    print("methods:", len(MAIN) + len(variants), "rows:", len(df))

    # ---- FR08 results table (test = official protocol; validation reported separately)
    tab = results_table(df, cfg, "test", MAIN + variants, None, min(nb, 500))
    tab.to_csv(met / "results_table.csv", index=False)
    results_table(df, cfg, "val", MAIN + variants, None, min(nb, 500)).query("group in ['ALL','TARGETS']").to_csv(
        met / "results_table_validation.csv", index=False)
    print("results table", tab.shape)

    # ---- Experiment 1: all methods vs independent and vs global (H1, full data, all sites)
    d1 = sel(df, "H1", 1.0)
    rows = []
    for m in MAIN:
        if m in ("independent",):
            continue
        for base in ("independent", "global"):
            if m == base:
                continue
            r = paired_compare(d1, base, m, cfg["stats"]["primary_eval"], nb)
            r["supported"] = rule_supported(r, cfg["stats"]["min_improvement_pct"])
            rows.append(r)
    pd.DataFrame(rows).to_csv(met / "exp1_paired_comparisons.csv", index=False)

    # ---- Experiment 2/3: improvement vs data kept, per level
    rows = []
    for lv in cfg["fleet"]["levels"]:
        for fr in cfg["fleet"]["scarcity"]:
            for grp in ("all", "targets"):
                d = sel(df, lv, fr, grp)
                for base in ("independent", "global"):
                    for new in ("collab_sim", "collab_uniform", "cluster"):
                        r = paired_compare(d, base, new, cfg["stats"]["primary_eval"], nb)
                        r.update(level=lv, scarcity=fr, group=grp)
                        rows.append(r)
    imp = pd.DataFrame(rows)
    imp.to_csv(met / "exp2_3_improvements.csv", index=False)

    # ---- Experiment 4: sensitivity (kappa, sigma, fixed alpha, uniform vs similarity), H1
    rows = []
    for fr in cfg["fleet"]["scarcity"]:
        for grp in ("all", "targets"):
            d = sel(df, "H1", fr, grp)
            for m in ["independent", "global", "collab_sim", "collab_uniform"] + variants:
                if m in d:
                    r = bootstrap_summary(d, m, cfg["stats"]["primary_eval"], min(nb, 500))
                    rows.append({"scarcity": fr, "group": grp, "method": m, "MAE": r["MAE"], "MAE_lo": r["MAE_lo"], "MAE_hi": r["MAE_hi"]})
    sens = pd.DataFrame(rows)
    sens.to_csv(met / "exp4_sensitivity.csv", index=False)
    rows = []
    for lv in cfg["fleet"]["levels"]:
        for fr in cfg["fleet"]["scarcity"]:
            r = paired_compare(sel(df, lv, fr, "targets"), "collab_uniform", "collab_sim", cfg["stats"]["primary_eval"], nb)
            r.update(level=lv, scarcity=fr); rows.append(r)
    pd.DataFrame(rows).to_csv(met / "exp4_uniform_vs_similarity.csv", index=False)

    # ---- kappa chosen, timing
    km = pd.DataFrame([{"level": m["level"], "seed": m["seed"], "scarcity": m["scarcity"], "kappa": m["kappa"],
                        **{f"sec_{k}": v for k, v in m["seconds"].items()}} for m in meta])
    km.to_csv(met / "run_summary.csv", index=False)
    km.groupby(["level", "scarcity"])["kappa"].agg(lambda s: s.value_counts().to_dict()).to_csv(met / "kappa_selected.csv")

    # ---- uncertainty coverage (H1)
    rows = []
    for fr in cfg["fleet"]["scarcity"]:
        for grp in ("all", "targets"):
            d = sel(df, "H1", fr, grp)
            for m in ("independent", "global", "collab_sim"):
                if f"{m}_lo" in d and d[f"{m}_lo"].notna().any():
                    for mode, tr in (("capped", "y_cap"), ("uncapped", "y_true")):
                        rows.append({"scarcity": fr, "group": grp, "method": m, "truth": mode, "nominal": 0.8,
                                     "coverage": interval_coverage(d[tr], d[f"{m}_lo"], d[f"{m}_hi"]),
                                     "mean_width": float((d[f"{m}_hi"] - d[f"{m}_lo"]).mean())})
    cov = pd.DataFrame(rows); cov.to_csv(met / "uncertainty_coverage.csv", index=False)

    # ---- cost experiment tables
    cost_cmp = None
    cpath = met / "cost_per_engine.parquet"
    if cpath.exists():
        cost = pd.read_parquet(cpath)
        tgt = set(cfg["fleet"]["target_sites"])
        scen = {"all sites, 100% data": cost[(cost["scarcity"] == 1.0)],
                "target sites, 25% data": cost[(cost["scarcity"] == 0.25) & cost["site"].isin(tgt)]}
        rows, summ = [], []
        for name, c in scen.items():
            for ratio, cr in c.groupby("ratio"):
                wide = cr.pivot_table(index=["seed", "engine_id"], columns="policy", values="cost").reset_index()
                wide["y_cap"] = 0.0; wide["y_true"] = 0.0
                summ.append(wide.drop(columns=["seed", "engine_id", "y_cap", "y_true"]).mean().rename(name).to_frame().T.assign(ratio=ratio))
                for base, new in (("predictive_independent", "predictive_collab_sim"), ("predictive_independent", "predictive_global"),
                                  ("predictive_global", "predictive_collab_sim"), ("run_to_failure", "predictive_collab_sim"),
                                  ("fixed_schedule", "predictive_collab_sim")):
                    r = paired_compare(wide, base, new, "capped", nb)
                    r.update(scenario=name, ratio=ratio, cost_base=r["MAE_base"], cost_new=r["MAE_new"],
                             supported=rule_supported(r, cfg["stats"]["min_improvement_pct"]))
                    rows.append(r)
        cost_cmp = pd.DataFrame(rows); cost_cmp.to_csv(met / "cost_comparisons.csv", index=False)
        pd.concat(summ).rename_axis("scenario").reset_index().to_csv(met / "cost_summary.csv", index=False)
        out = cost.groupby(["scarcity", "ratio", "policy"])["cost"].mean().unstack()
        out.to_csv(met / "cost_summary_by_scarcity.csv")
        oc = cost.groupby(["scarcity", "ratio", "policy"])["outcome"].apply(lambda s: (s == "failure").mean()).unstack()
        oc.to_csv(met / "failure_rate_by_policy.csv")

    # ---- hypotheses
    hyp, extra = evaluate_hypotheses(df, meta, cost_cmp, cfg)
    hyp.to_csv(met / "hypotheses.csv", index=False)
    extra["rq4_obs"].to_csv(met / "rq4_site_observations.csv", index=False)
    with open(met / "hypotheses.md", "w", encoding="utf-8") as f:
        f.write("| ID | Hypothesis | Outcome | Evidence |\n|---|---|---|---|\n")
        for r in hyp.itertuples():
            hypothesis = r.hypothesis.replace("|", r"\|")
            evidence = r.evidence.replace("|", r"\|")
            f.write(f"| {r.id} | {hypothesis} | **{r.outcome}** | {evidence} |\n")
    n_comp = len(imp) + len(pd.read_csv(met / "exp1_paired_comparisons.csv")) + (len(cost_cmp) if cost_cmp is not None else 0)
    (met / "n_comparisons.txt").write_text(str(n_comp))
    print(hyp[["id", "outcome"]].to_string(index=False))

    # ================= figures =================
    plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
    mk = lambda lv, fr, grp, m: bootstrap_summary(sel(df, lv, fr, grp), m, cfg["stats"]["primary_eval"], 500)   # noqa: E731
    # fig1: Experiment 1 bars
    fig1, ax = plt.subplots(figsize=(7, 3.4))
    vals = [mk("H1", 1.0, "all", m) for m in MAIN]
    ax.bar(range(len(MAIN)), [v["MAE"] for v in vals], yerr=[[v["MAE"] - v["MAE_lo"] for v in vals], [v["MAE_hi"] - v["MAE"] for v in vals]],
           color=[COL[m] for m in MAIN], capsize=3)
    ax.set_xticks(range(len(MAIN))); ax.set_xticklabels([LABEL[m] for m in MAIN], rotation=30, ha="right")
    ax.set_ylabel("Test MAE (cycles, capped RUL)"); ax.set_title("Experiment 1: all methods, H1, full data (95% bootstrap CI)")
    fig1.tight_layout(); fig1.savefig(fig / "fig1_exp1_baselines.png"); plt.close(fig1)
    # fig2: scarcity curves (targets)
    fr_list = sorted(cfg["fleet"]["scarcity"])
    fig2, axes = plt.subplots(1, 3, figsize=(11, 3.3), sharey=False)
    for ax, lv in zip(axes, cfg["fleet"]["levels"]):
        for m in ("independent", "global", "global_siteid", "cluster", "collab_uniform", "collab_sim"):
            v = [mk(lv, f, "targets", m) for f in fr_list]
            ax.plot([f * 100 for f in fr_list], [x["MAE"] for x in v], marker="o", label=LABEL[m], color=COL[m])
            ax.fill_between([f * 100 for f in fr_list], [x["MAE_lo"] for x in v], [x["MAE_hi"] for x in v], color=COL[m], alpha=0.12)
        ax.set_xscale("log"); ax.set_xticks([10, 25, 50, 100]); ax.set_xticklabels(["10%", "25%", "50%", "100%"])
        ax.set_title(f"{lv}: target sites"); ax.set_xlabel("Share of target-site training engines kept")
    axes[0].set_ylabel("Test MAE (cycles)"); axes[0].legend(fontsize=7)
    fig2.tight_layout(); fig2.savefig(fig / "fig2_scarcity_curves.png"); plt.close(fig2)
    # fig3: improvement vs independent and vs global by scarcity
    fig3, axes = plt.subplots(1, 2, figsize=(9, 3.3), sharey=True)
    for ax, base in zip(axes, ("independent", "global")):
        for lv, ls in zip(cfg["fleet"]["levels"], ("-", "--", ":")):
            x = imp[(imp["base"] == base) & (imp["new"] == "collab_sim") & (imp["level"] == lv) & (imp["group"] == "targets")].sort_values("scarcity")
            ax.errorbar(x["scarcity"] * 100, x["improvement_pct"], yerr=[x["improvement_pct"] - x["imp_lo"], x["imp_hi"] - x["improvement_pct"]],
                        marker="o", ls=ls, capsize=2, label=lv)
        ax.axhline(0, color="k", lw=0.7); ax.axhline(5, color="grey", lw=0.7, ls=":")
        ax.set_xscale("log"); ax.set_xticks([10, 25, 50, 100]); ax.set_xticklabels(["10%", "25%", "50%", "100%"])
        ax.set_title(f"Collaborative vs {base} (target sites)"); ax.set_xlabel("Share of target-site data kept")
    axes[0].set_ylabel("MAE improvement (%)"); axes[0].legend(title="Heterogeneity")
    fig3.tight_layout(); fig3.savefig(fig / "fig3_improvement_vs_scarcity.png"); plt.close(fig3)
    # fig4: gain vs distance
    obs = extra["rq4_obs"]
    fig4, ax = plt.subplots(figsize=(5.5, 3.6))
    for lv, c in zip(cfg["fleet"]["levels"], ("#1b9e77", "#d95f02", "#7570b3")):
        o = obs[obs["level"] == lv]
        ax.scatter(o["borrow_dist"], o["gain_pct"], s=14, alpha=0.6, label=lv, color=c)
    ax.axhline(0, color="k", lw=0.7); ax.set_xlabel("Weighted distance to donor sites (relative to median)")
    ax.set_ylabel("Gain over independent (%)"); ax.legend(title="Heterogeneity"); ax.set_title("RQ4: gain vs similarity (target sites)")
    fig4.tight_layout(); fig4.savefig(fig / "fig4_gain_vs_distance.png"); plt.close(fig4)
    # fig5: sensitivity
    fig5, axes = plt.subplots(1, 3, figsize=(11, 3.2), sharey=True)
    for ax, (kind, title) in zip(axes, (("kappa", "kappa (alpha = n/(n+kappa))"), ("sigma", "sigma multiplier"), ("alpha", "fixed alpha"))):
        for fr, c in zip((1.0, 0.25, 0.1), ("#1b9e77", "#d95f02", "#7570b3")):
            s = sens[(sens["group"] == "targets") & (sens["scarcity"] == fr) & sens["method"].str.startswith(f"collab_sim_{kind}")].copy()
            s["x"] = s["method"].str.replace(f"collab_sim_{kind}", "").astype(float)
            s = s.sort_values("x")
            ax.plot(s["x"], s["MAE"], marker="o", color=c, label=f"{fr:.0%} data")
            if kind == "alpha":
                u = sens[(sens["group"] == "targets") & (sens["scarcity"] == fr) & sens["method"].str.startswith("collab_uniform_alpha")].copy()
                u["x"] = u["method"].str.replace("collab_uniform_alpha", "").astype(float)
                ax.plot(u.sort_values("x")["x"], u.sort_values("x")["MAE"], ls="--", marker="x", color=c, alpha=0.6)
        ax.set_xlabel(title); 
        if kind != "alpha":
            ax.set_xscale("log")
    axes[0].set_ylabel("Test MAE (target sites, H1)"); axes[0].legend(); axes[2].set_title("dashed = uniform weights", fontsize=8)
    fig5.tight_layout(); fig5.savefig(fig / "fig5_sensitivity.png"); plt.close(fig5)
    # fig6: error distributions (targets, 25%)
    fig6, ax = plt.subplots(figsize=(6.5, 3.4))
    d = sel(df, "H1", 0.25, "targets")
    ax.boxplot([(d[m] - d["y_cap"]).to_numpy() for m in ("independent", "global", "cluster", "collab_sim")], showfliers=False,
               tick_labels=[LABEL[m] for m in ("independent", "global", "cluster", "collab_sim")])
    ax.axhline(0, color="k", lw=0.7); ax.set_ylabel("Prediction error (cycles; + = late)"); ax.set_title("Error distribution, H1, 25% data, target sites")
    fig6.tight_layout(); fig6.savefig(fig / "fig6_error_distributions.png"); plt.close(fig6)
    # fig7: cost
    if cost_cmp is not None:
        c = pd.read_parquet(cpath)
        fig7, axes = plt.subplots(1, 2, figsize=(9, 3.3), sharey=True)
        for ax, (name, cc) in zip(axes, (("All sites, 100% data", c[c["scarcity"] == 1.0]),
                                         ("Target sites, 25% data", c[(c["scarcity"] == 0.25) & c["site"].isin(cfg["fleet"]["target_sites"])]))):
            pv = cc.groupby(["ratio", "policy"])["cost"].mean().unstack()
            pv = pv[["run_to_failure", "fixed_schedule", "predictive_independent", "predictive_global", "predictive_collab_sim", "perfect_knowledge"]]
            pv.plot(kind="bar", ax=ax, width=0.8); ax.set_title(name); ax.set_xlabel("C_fail : C_prev"); ax.tick_params(axis="x", rotation=0)
        axes[0].set_ylabel("Mean cost per engine (illustrative units)"); axes[1].legend(fontsize=6)
        axes[0].legend().remove()
        fig7.tight_layout(); fig7.savefig(fig / "fig7_cost_policies.png"); plt.close(fig7)
    # fig8: similarity (seed 0, H1/H2, full data)
    fig8, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for ax, lv in zip(axes, cfg["fleet"]["levels"]):
        m = [x for x in meta if x["level"] == lv and x["seed"] == 0 and x["scarcity"] == 1.0][0]
        W = np.array(m["W"]); im = ax.imshow(W, cmap="viridis"); ax.set_title(f"{lv}: weights w_sk (seed 0)")
        ax.set_xlabel("donor site k"); ax.set_ylabel("site s"); plt.colorbar(im, ax=ax, fraction=0.046)
    fig8.tight_layout(); fig8.savefig(fig / "fig8_similarity_weights.png"); plt.close(fig8)
    print("figures written to", fig)


if __name__ == "__main__":
    main()
