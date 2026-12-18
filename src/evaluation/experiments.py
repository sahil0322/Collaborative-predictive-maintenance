"""Run one (level, seed) of the experiment grid: every scarcity scenario, every method, plus ablations."""
from __future__ import annotations
import time
import numpy as np
import pandas as pd
from ..data.fleet import Fleet, build_fleet
from ..data.pipeline import prepare_fleet_data
from ..models.learners import make_regressor
from ..models.independent import fit_independent
from ..models.global_model import fit_global, fit_global_siteid, site_onehot
from ..models.baselines import ConstantModel, cluster_sites, fit_cluster_models
from ..models.collaborative import (softmax_weights, uniform_weights, alpha_from_size, combine, tune_kappa)
from ..similarity.site_similarity import (engine_stats, site_representation, standardise, distance_matrix, median_sigma)

MAIN_METHODS = ["constant", "independent", "global", "global_siteid", "global_linear", "cluster",
                "collab_uniform", "collab_sim"]


def build_eval_table(fd, fleet: Fleet, cap: float) -> pd.DataFrame:
    rows = []
    for s in range(fleet.n_sites):
        for e in fleet.site_val[s]:
            T = fd.slices[e][1] - fd.slices[e][0]
            for c in fleet.val_cuts[e]:
                rows.append(("val", e, s, c, fd.row_at_cycle(e, c), float(T - c)))
        for e in fleet.site_test[s]:
            r = fd.last_row(e)
            rows.append(("test", e, s, int(fd.meta["cycle"].iat[r]), r, float(fd.meta["rul"].iat[r])))
    E = pd.DataFrame(rows, columns=["split", "engine_id", "site", "cut", "row", "y_true"])
    E["y_cap"] = np.minimum(E["y_true"], cap)
    E["is_target"] = E["site"].isin(fleet.targets)
    return E


def _train_targets(fd, cap):
    y = np.minimum(fd.meta["rul"].to_numpy(), cap)
    return np.nan_to_num(y, nan=0.0)   # only rows of train engines are ever used for fitting


def run_level_seed(cfg: dict, data: dict, catalog: dict, level: str, seed: int, save_dir=None) -> dict:
    cap = cfg["rul"]["cap"]
    fleet = build_fleet(cfg, catalog, level, seed)
    if save_dir:
        fleet.save(save_dir)
    fd = prepare_fleet_data(data, fleet, cfg)
    K = fleet.n_sites
    E = build_eval_table(fd, fleet, cap)
    y_all = _train_targets(fd, cap)
    est = engine_stats(fd, [e for s in fleet.site_train for e in s])
    Xe, se = fd.X[E["row"].to_numpy()], E["site"].to_numpy()
    is_val = (E["split"] == "val").to_numpy()
    factory = lambda: make_regressor(cfg["model"]["base"], cfg)             # noqa: E731
    lin_factory = lambda: make_regressor("linear", cfg)                      # noqa: E731
    ccfg, ucfg = cfg["collab"], cfg["uncertainty"]
    do_unc = ucfg["enabled"] and level in ucfg["levels"]
    cache, qcache = {}, {}
    out = {"eval": [], "meta": [], "cost": [], "dash": []}
    cost_cfg, dash_cfg = cfg["cost_experiment"], cfg["dashboard_run"]
    for frac in cfg["fleet"]["scarcity"]:
        kept = fleet.kept(frac)
        keys = [tuple(k) for k in kept]
        krows = [fd.rows(k) for k in kept]
        n_eng = np.array([len(k) for k in kept])
        pooled = np.concatenate(krows)
        pooled_sites = np.concatenate([np.full(len(r), s) for s, r in enumerate(krows)])
        times = {}
        # --- site representations, similarity, clusters (training engines of each site only)
        R = np.vstack([site_representation(est, k) for k in kept])
        Rz = standardise(R)
        D = distance_matrix(Rz)
        sigma = median_sigma(D)
        # --- independent / global / baselines
        models, times["independent"] = fit_independent(fd.X, y_all, krows, factory, cache, keys)
        P = np.column_stack([m.predict(Xe) for m in models])                 # P[i,k] = f_k(x_i)
        gm, times["global"] = fit_global(fd.X, y_all, pooled, factory)
        gid, times["global_siteid"] = fit_global_siteid(fd.X, y_all, pooled, pooled_sites, K, factory)
        lin, times["global_linear"] = fit_global(fd.X, y_all, pooled, lin_factory)
        const = ConstantModel(np.median(y_all[pooled]))
        t0 = time.perf_counter()
        labels = cluster_sites(Rz, ccfg["n_clusters"])
        cmodels = fit_cluster_models(fd.X, y_all, krows, labels, factory)
        times["cluster"] = time.perf_counter() - t0

        def cluster_pred(X, sites):
            res = np.zeros(len(X))
            for c, m in cmodels.items():
                msk = labels[sites] == c
                if msk.any():
                    res[msk] = m.predict(X[msk])
            return res

        # --- collaborative: kappa tuned on validation engines only (sigma = median heuristic)
        t0 = time.perf_counter()
        W_sim, W_uni = softmax_weights(D, sigma), uniform_weights(K)
        kappa, kscores = tune_kappa(P[is_val], se[is_val], E["y_cap"].to_numpy()[is_val], W_sim, n_eng, ccfg["kappa_grid"])
        alpha = alpha_from_size(n_eng, kappa)
        times["collab"] = time.perf_counter() - t0
        pred = {"constant": const.predict(Xe), "independent": P[np.arange(len(P)), se], "global": gm.predict(Xe),
                "global_siteid": gid.predict(np.hstack([Xe, site_onehot(se, K)])), "global_linear": lin.predict(Xe),
                "cluster": cluster_pred(Xe, se),
                "collab_uniform": combine(P, se, W_uni, alpha), "collab_sim": combine(P, se, W_sim, alpha)}
        # --- Experiment 4 variants (cheap: recombination of the same site models)
        for k in sorted(set(ccfg["kappa_grid"]) | set(ccfg.get("kappa_sens_extra", []))):
            pred[f"collab_sim_kappa{k}"] = combine(P, se, W_sim, alpha_from_size(n_eng, k))
        for m in ccfg["sigma_mult_grid"]:
            pred[f"collab_sim_sigma{m}"] = combine(P, se, softmax_weights(D, sigma * m), alpha)
        for a in ccfg["fixed_alphas"]:
            pred[f"collab_sim_alpha{a}"] = combine(P, se, W_sim, a)
            pred[f"collab_uniform_alpha{a}"] = combine(P, se, W_uni, a)
        # --- uncertainty (80% interval from 10%/90% quantile models)
        if do_unc:
            t0 = time.perf_counter()
            q_lo, q_hi = ucfg["quantiles"]
            Pq = {}
            for q in (q_lo, q_hi):
                qf = lambda q=q: make_regressor(cfg["model"]["base"], cfg, quantile=q)   # noqa: E731
                ms = []
                for s in range(K):
                    key = (s, keys[s], q)
                    if key not in qcache:
                        qcache[key] = qf().fit(fd.X[krows[s]], y_all[krows[s]])
                    ms.append(qcache[key])
                Pq[q] = np.column_stack([m.predict(Xe) for m in ms])
                pred[f"global_q{q}"] = qf().fit(fd.X[pooled], y_all[pooled]).predict(Xe)
            lo_i, hi_i = Pq[q_lo][np.arange(len(P)), se], Pq[q_hi][np.arange(len(P)), se]
            lo_c, hi_c = combine(Pq[q_lo], se, W_sim, alpha), combine(Pq[q_hi], se, W_sim, alpha)
            lo_g, hi_g = pred.pop(f"global_q{q_lo}"), pred.pop(f"global_q{q_hi}")
            for nm, lo, hi in (("independent", lo_i, hi_i), ("global", lo_g, hi_g), ("collab_sim", lo_c, hi_c)):
                pred[f"{nm}_lo"], pred[f"{nm}_hi"] = np.minimum(lo, hi), np.maximum(lo, hi)
            times["uncertainty"] = time.perf_counter() - t0
        df = E.copy()
        df.insert(0, "scarcity", frac)
        df.insert(0, "seed", seed)
        df.insert(0, "level", level)
        for k, v in pred.items():
            df[k] = v.astype(np.float32)
        out["eval"].append(df)
        out["meta"].append({"level": level, "seed": seed, "scarcity": frac, "kappa": kappa, "kappa_scores": kscores,
                            "sigma": sigma, "n_engines": n_eng.tolist(), "alpha": alpha.tolist(),
                            "D": D.tolist(), "W": W_sim.tolist(), "clusters": labels.tolist(), "R": R.tolist(),
                            "targets": fleet.targets, "seconds": times, "sensors": fd.sensors,
                            "n_train_rows": int(len(pooled))})

        # --- per-cycle predictions for cost simulation / dashboard (trailing features => only history up to t)
        def predict_rows(rows, sites):
            Xr = fd.X[rows]
            Pr = np.column_stack([m.predict(Xr) for m in models])
            return {"independent": Pr[np.arange(len(Pr)), sites], "global": gm.predict(Xr),
                    "collab_sim": combine(Pr, sites, W_sim, alpha)}

        es = fleet.engine_site()
        if level in cost_cfg["levels"] and frac in cost_cfg["scarcity"]:
            veng = [e for s in fleet.site_val for e in s]
            rows = fd.rows(veng)
            sites = np.array([es[e] for e in fd.meta["engine_id"].to_numpy()[rows]])
            c = fd.meta.iloc[rows][["engine_id", "cycle", "rul"]].reset_index(drop=True)
            c.insert(0, "scarcity", frac); c.insert(0, "seed", seed); c.insert(0, "level", level)
            c["site"] = sites
            for k, v in predict_rows(rows, sites).items():
                c[k] = v.astype(np.float32)
            out["cost"].append(c)
        if level == dash_cfg["level"] and seed == dash_cfg["seed"] and frac in dash_cfg["scarcity"]:
            teng = [e for s in fleet.site_test for e in s]
            rows = fd.rows(teng)
            sites = np.array([es[e] for e in fd.meta["engine_id"].to_numpy()[rows]])
            c = fd.meta.iloc[rows][["engine_id", "subset", "cycle", "rul"]].reset_index(drop=True)
            c.insert(0, "scarcity", frac)
            c["site"] = sites
            for k, v in predict_rows(rows, sites).items():
                c[k] = v.astype(np.float32)
            zc = [fd.names.index(f"cur_{s}") for s in fd.sensors]
            for j, s in enumerate(fd.sensors):
                c[f"z_{s}"] = fd.X[rows][:, zc[j]]
            out["dash"].append(c)
    return out
