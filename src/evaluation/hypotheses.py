"""Section 2.3 / 9.5: hypothesis outcomes under rules held fixed for the full analysis. RQ3–RQ6 operational rules were defined after a preliminary seed-0 run.

Rule (default): a hypothesis is 'supported' when the 95% bootstrap interval of the paired MAE difference excludes zero
in the claimed direction AND the improvement is at least 5%. Otherwise it is 'not supported'. All comparisons use test
engines at their last cycle and the capped RUL target (config stats.primary_eval).
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from .statistics import (paired_compare, rule_supported, rule_worse, improvement_difference,
                         cluster_bootstrap_corr)


def sel(df, level, frac, group="all", split="test"):
    m = (df["level"] == level) & (df["scarcity"] == frac) & (df["split"] == split)
    if group == "targets":
        m &= df["is_target"]
    return df[m]


def rq4_observations(df: pd.DataFrame, meta: list, split="test", mode="capped", min_engines=3) -> pd.DataFrame:
    """One row per (level, seed, scarcity, target site): collaboration gain vs distance to the sites it borrows from."""
    lut = {(m["level"], m["seed"], m["scarcity"]): m for m in meta}
    truth = "y_cap" if mode == "capped" else "y_true"
    rows = []
    d = df[(df["split"] == split) & df["is_target"]]
    for (lv, sd, fr, s), g in d.groupby(["level", "seed", "scarcity", "site"]):
        if len(g) < min_engines:
            continue
        m = lut[(lv, sd, fr)]
        D, W = np.array(m["D"]), np.array(m["W"])
        med = np.median(D[np.triu_indices(len(D), 1)])
        mi, mc = (g["independent"] - g[truth]).abs().mean(), (g["collab_sim"] - g[truth]).abs().mean()
        rows.append({"level": lv, "seed": sd, "scarcity": fr, "site": s, "n_test": len(g),
                     "borrow_dist": float((W[s] * D[s]).sum() / med), "mean_dist": float(D[s].sum() / (len(D) - 1) / med),
                     "mae_ind": mi, "mae_collab": mc, "gain_pct": 100 * (mi - mc) / mi})
    return pd.DataFrame(rows)


def evaluate_hypotheses(df: pd.DataFrame, meta: list, cost_cmp: pd.DataFrame | None, cfg: dict) -> tuple[pd.DataFrame, dict]:
    st = cfg["stats"]
    mode, nb, thr = st["primary_eval"], st["n_boot"], st["min_improvement_pct"]
    pc = lambda d, b, n: paired_compare(d, b, n, mode, nb)       # noqa: E731
    rows, detail = [], {}

    def add(rq, claim, supported, evidence):
        rows.append({"id": rq, "hypothesis": claim, "outcome": "supported" if supported else "not supported",
                     "evidence": evidence})

    fmt = lambda r: (f"{r['base']}->{r['new']}: MAE {r['MAE_base']:.2f}->{r['MAE_new']:.2f}, improvement "
                     f"{r['improvement_pct']:+.1f}% (95% CI {r['imp_lo']:+.1f} to {r['imp_hi']:+.1f}), Wilcoxon p={r['wilcoxon_p']:.3g}")
    # RQ1
    r1 = pc(sel(df, "H1", 1.0), "independent", "collab_sim")
    r1t = pc(sel(df, "H1", 1.0, "targets"), "independent", "collab_sim")
    detail["RQ1"] = {"all_sites": r1, "target_sites": r1t}
    add("RQ1", "Collaborative MAE < independent MAE on average across sites (H1, full data)", rule_supported(r1, thr),
        "all sites " + fmt(r1) + " | target sites " + fmt(r1t))
    # RQ2
    r2 = {lv: pc(sel(df, lv, 1.0), "global", "collab_sim") for lv in ("H0", "H1", "H2")}
    detail["RQ2"] = r2
    ok = rule_supported(r2["H1"], thr) and rule_supported(r2["H2"], thr) and not rule_supported(r2["H0"], thr)
    add("RQ2", "Collaborative beats global when heterogeneous (H1,H2); global equal or better when near-identical (H0)", ok,
        " | ".join(f"{lv}: " + fmt(r) for lv, r in r2.items()))
    # RQ3
    fr = sorted(cfg["fleet"]["scarcity"], reverse=True)
    t = sel(df, "H1", None, "targets").iloc[0:0]
    dH1 = df[(df["level"] == "H1") & (df["split"] == "test") & df["is_target"]]
    per = {f: pc(dH1[dH1["scarcity"] == f], "independent", "collab_sim") for f in fr}
    idiff = improvement_difference(dH1, "independent", "collab_sim", 1.0, min(fr), mode, nb)
    detail["RQ3"] = {"per_fraction": per, "difference": idiff}
    monotone = all(per[a]["improvement_pct"] <= per[b]["improvement_pct"] + 1e-9 for a, b in zip(fr[:-1], fr[1:]))
    add("RQ3", f"MAE improvement over independent grows as target-site data shrinks (H1, target sites)",
        idiff["lo"] > 0 and idiff["diff_pp"] >= st["rq3_min_pp"],
        "improvement by data kept: " + ", ".join(f"{f:.0%}: {per[f]['improvement_pct']:+.1f}%" for f in fr) +
        f"; change from 100% to {min(fr):.0%} = {idiff['diff_pp']:+.1f} pp (95% CI {idiff['lo']:+.1f} to {idiff['hi']:+.1f}); "
        f"monotone={monotone}")
    # RQ4
    obs = rq4_observations(df, meta, mode=mode)
    obs["stratum"] = obs["level"] + "_" + obs["scarcity"].astype(str)
    rho, lo, hi = cluster_bootstrap_corr(obs["borrow_dist"].to_numpy(), obs["gain_pct"].to_numpy(),
                                         obs["stratum"].to_numpy(), obs["seed"].to_numpy(), n_boot=min(nb, 1000))
    neg = float((obs["gain_pct"] < 0).mean())
    detail["RQ4"] = {"rho": rho, "lo": lo, "hi": hi, "neg_share": neg, "n_obs": len(obs)}
    add("RQ4", "Collaboration gains fall as similarity falls (borrowing distance up), possibly turning negative",
        rho < 0 and hi < 0,
        f"within-stratum rank correlation between borrowing distance and gain = {rho:+.2f} (95% CI {lo:+.2f} to {hi:+.2f}, "
        f"{len(obs)} site-runs); negative transfer in {neg:.0%} of site-runs")
    # RQ5
    cells, worse = [], []
    for lv in ("H0", "H1", "H2"):
        for label, d in ((f"{lv} full data, all sites", sel(df, lv, 1.0)), (f"{lv} 25% data, target sites", sel(df, lv, 0.25, "targets"))):
            mi, mg = (np.abs(d["independent"] - d["y_cap"]).mean(), np.abs(d["global"] - d["y_cap"]).mean())
            best = "independent" if mi <= mg else "global"
            r = pc(d, best, "collab_sim")
            cells.append((label, best, r)); worse.append(rule_worse(r, thr))
    detail["RQ5"] = cells
    add("RQ5", "Performance degrades gracefully across H0-H2 (collaborative never significantly worse than the better of independent/global)",
        not any(worse), " | ".join(f"{lab}: vs {b} {r['improvement_pct']:+.1f}% ({'WORSE' if w else 'ok'})"
                                    for (lab, b, r), w in zip(cells, worse)))
    # RQ6
    if cost_cmp is not None and len(cost_cmp):
        sub = cost_cmp[(cost_cmp["new"] == "predictive_collab_sim") & (cost_cmp["base"] == "predictive_independent")]
        ok6 = len(sub) > 0 and bool(sub["supported"].all())
        add("RQ6", "Lower RUL error leads to lower total cost for collaborative vs independent, at cost ratios 5/10/20", ok6,
            " | ".join(f"{r.scenario} ratio {int(r.ratio)}: cost {r.cost_base:.3f}->{r.cost_new:.3f} ({r.improvement_pct:+.1f}%, "
                       f"CI {r.imp_lo:+.1f} to {r.imp_hi:+.1f})" for r in sub.itertuples()))
    return pd.DataFrame(rows), {"detail": detail, "rq4_obs": obs}
