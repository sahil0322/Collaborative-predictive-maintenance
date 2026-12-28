# Collaborative Intelligence for Predictive Maintenance of Industrial Asset Fleets — Research Report

*Simulated data only (NASA C-MAPSS). Costs are illustrative. Nothing here is industrial validation.*
*Every number below is produced by `make reproduce`; tables are in `results/metrics/`, figures in `results/figures/`.*

## 1. Summary

A site with little run-to-failure history can predict Remaining Useful Life (RUL) much better by borrowing from other sites' models than by learning alone, and the benefit grows as the site's data shrinks. However, **in this design a plain global model (all data pooled) was better than the proposed similarity-weighted collaboration, and similarity weights added nothing over uniform weights.**

| Question | Outcome |
|---|---|
| RQ1 collaborative beats independent | **Supported**: MAE 20.09 → 16.99 (+15.4%, 95% CI +13.0 to +17.9) |
| RQ2 collaborative beats global when heterogeneous | **Not supported**: global was better at H0, H1 and H2 |
| RQ3 gain grows as data shrinks | **Supported**: +15.3% at full data → +35.3% with 2 of 10 training engines per target site (nominal 10% setting) (difference +20.0 pp, CI +17.1 to +22.8) |
| RQ4 gain falls as similarity falls | **Not supported**: correlation +0.13 (CI 0.00 to +0.26), the wrong sign |
| RQ5 graceful degradation across H0–H2 | **Not supported**: collaborative was significantly worse than global in 5 of 6 cells |
| RQ6 lower error ⇒ lower cost | **Not supported under the strict all-scenarios rule**; supported for all sites at full data (+9% to +18%) but not conclusive for 25%-data target sites |

A well-documented finding that collaboration does not beat the strongest baseline is a valid result under the PRD (Section 18.3).

## 2. What was built

- **Fleet simulator** (`src/data/fleet.py`): 8 sites of sizes 20, 10, 10, 10, 10, 10, 5, 5 training engines; ~20% of engines held out per subset as validation; test engines assigned to sites in proportion to each site's training composition. Heterogeneity: **H0** FD001 only; **H1** each site a different FD001/FD002 mix; **H2** alternating FD001-only and FD002-only sites. Nominal scarcity settings (100/50/25/10%) are applied to target sites 4 and 5, which each start with 10 training engines. Integer rounding and the two-engine minimum retain 10/5/3/2 engines (actual 100/50/30/20%). 10 seeds × 3 levels × 4 scarcity levels = 120 fleet runs.
- **Features** (`src/features`): 14 retained sensors (decided from data: constant or near-constant sensors dropped), per-operating-condition normalisation fitted on training engines only, trailing-window mean/std/slope, lag, operating settings, cycle count (74 features).
- **Methods** (histogram gradient boosting for the learned nonlinear models, with hyperparameters selected on validation data): constant median, independent, global, global + site ID, global linear, cluster sharing, collaborative with uniform weights (ablation), collaborative with similarity weights (proposed).
- **Collaborative model**: ŷ = α_s f_s(x) + (1−α_s) Σ_{k≠s} w_sk f_k(x), α_s = n_s/(n_s+κ), w from a Gaussian kernel on site distances with σ = median pairwise distance, κ chosen on validation engines from {2, 5, 10, 20}.
- **Evaluation**: official protocol (RUL at the last cycle of each test engine), MAE, RMSE, C-MAPSS score, bootstrap 95% intervals resampling engines, paired Wilcoxon tests, effect sizes. Validation truncation at random cycles is reported separately.
- **Cost experiment**: policies simulated cycle by cycle on held-out validation engines, thresholds chosen by 2-fold cross-fitting over engines.

Tuned on validation engines only: RUL cap = 150 (grid {100, 125, 150}); learner settings = first grid entry (`configs/tuned.yaml`, `results/experiment_logs/tuning_log.json`).

## 3. Results

Main numbers use the capped RUL target and test engines at their last cycle. Heterogeneity levels have different test populations, so MAE is compared **within** a level, not across levels.

### Experiment 1: all methods, H1, full data, all sites (`fig1_exp1_baselines.png`)

| Method | MAE (95% CI) | RMSE |
|---|---|---|
| Constant (median) | 44.40 (41.47–47.82) | 53.86 |
| Independent | 20.09 (18.91–21.44) | 27.14 |
| Global | **16.00** (14.78–17.25) | 21.55 |
| Global + site ID | 16.47 (15.27–17.69) | 22.27 |
| Global (linear) | 20.07 (18.74–21.58) | 24.54 |
| Cluster sharing | 17.83 (16.70–19.04) | 24.04 |
| Collaborative, uniform weights | 17.02 (15.82–18.39) | 22.29 |
| Collaborative, similarity weights | 16.99 (15.79–18.32) | 22.27 |

Collaborative vs independent: +15.4%. Collaborative vs global: −6.1% (CI −10.3 to −2.3, Wilcoxon p = 0.005). Global beats independent by +20.3%. On the uncapped target the ordering is the same (independent 22.15, global 18.06, collaborative 19.05). The C-MAPSS score also favours the pooled and collaborative models over independent by a wide margin (see `results_table.csv`).

### Experiments 2–3: data scarcity, target sites, test MAE (`fig2`, `fig3`)

Column headings and archived figures refer to nominal retention. Actual retention is 100%, 50%, 30% and 20%, respectively.

| Level | Method | 100% | 50% | 25% | 10% |
|---|---|---|---|---|---|
| H0 | Independent | 19.34 | 20.32 | 22.92 | 25.78 |
| H0 | Global | 15.50 | 15.52 | 15.70 | 15.82 |
| H0 | Collaborative | 15.33 | 15.11 | 15.44 | 15.20 |
| H1 | Independent | 20.56 | 21.83 | 24.12 | 27.68 |
| H1 | Global | 16.27 | 16.32 | 16.46 | 16.55 |
| H1 | Collaborative | 17.40 | 17.48 | 17.68 | 17.91 |
| H2 | Independent | 18.74 | 21.74 | 26.09 | 26.77 |
| H2 | Global | 15.87 | 15.92 | 16.01 | 16.02 |
| H2 | Collaborative | 16.86 | 17.11 | 17.87 | 17.72 |

Independent models degrade steadily as target-site data shrinks; collaborative and global models barely move, because they rely mostly on other sites' data. At H0 with scarce data, collaborative is at least as good as global (it is +1.7% better at 25% data). At H1 and H2 global is better throughout. Cluster sharing sits between independent and collaborative.

### Experiment 4: sensitivity (`fig5_sensitivity.png`)

- **Uniform vs similarity weights** (target sites): differences are all within ±1.3% and every 95% interval includes zero (`exp4_uniform_vs_similarity.csv`). Similarity weighting did not help.
- **Why (diagnostic, not a hypothesis test):** at H2 the mean weight placed on same-engine-type donors was 0.46 against 0.43 under uniform weights, and distances to same-type sites were only modestly smaller (9.4 vs 10.8). After per-condition normalisation the site representations separate FD001-like from FD002-like sites only weakly, so the kernel weights stay close to uniform.
- **κ:** the selected value was 20 (the top of the PRD grid) in most runs (`kappa_selected.csv`). Extra sensitivity points κ = 50 and 100 (never selectable) gave no further gain (17.63 and 17.64 vs 17.66, H1, 25% data), so the boundary is not hiding a large improvement.
- **σ:** very small σ (0.25× median) hurts (19.42 vs 17.68); σ ≥ 1× is flat.
- **Fixed α:** higher self-trust is worse (α = 0.2: 17.79, α = 0.8: 21.80, H1 25% data). Data-size-based α matches the best fixed value but does not beat it.

### Experiment 5: maintenance cost (`fig7_cost_policies.png`)

Mean cost per engine, illustrative units (all sites, 100% data):

| C_fail : C_prev | Run to failure | Fixed schedule | Predictive: independent | Predictive: global | Predictive: collaborative | Perfect knowledge |
|---|---|---|---|---|---|---|
| 5 | 10.00 | 2.38 | 1.94 | 1.69 | 1.76 | 1.51 |
| 10 | 15.00 | 2.45 | 2.13 | 1.73 | 1.84 | 1.51 |
| 20 | 25.00 | 2.57 | 2.44 | 1.83 | 1.99 | 1.51 |

Collaborative cuts cost vs independent by 9.0%, 13.7% and 18.3% at ratios 5, 10 and 20 (all intervals exclude zero). Global is cheaper still, but its difference from collaborative is not statistically clear (intervals include zero). For target sites with 25% data the same direction holds (+13.1%, +16.6%, +21.8%) but the intervals at ratios 10 and 20 include zero. Unplanned failures: independent 3.1%, collaborative 1.5%, global 1.0% of engines.

### Uncertainty (`uncertainty_coverage.csv`)

The 80% quantile intervals are poorly calibrated: coverage of the capped truth was 0.44 for independent and collaborative models (mean width ≈ 30 cycles) and 0.74 for global (width ≈ 48). They are over-confident and should not be used as real prediction intervals without calibration.

## 4. Hypothesis outcomes

The general comparison rule uses a 95% paired MAE difference interval excluding zero in the claimed direction and an improvement of at least 5%. Specific RQ3–RQ6 operational rules were defined after a preliminary seed-0 run, then held fixed. Scenario percentages in the evidence refer to nominal settings. 187 paired comparisons were computed in total, so isolated single wins should not be read as proof.

| ID | Hypothesis | Outcome | Evidence |
|---|---|---|---|
| RQ1 | Collaborative MAE < independent MAE on average across sites (H1, full data) | **supported** | all sites independent->collab_sim: MAE 20.09->16.99, improvement +15.4% (95% CI +13.0 to +17.9), Wilcoxon p=1.38e-28 \| target sites independent->collab_sim: MAE 20.56->17.40, improvement +15.3% (95% CI +11.4 to +19.1), Wilcoxon p=9.62e-15 |
| RQ2 | Collaborative beats global when heterogeneous (H1,H2); global equal or better when near-identical (H0) | **not supported** | H0: global->collab_sim: MAE 15.52->16.76, improvement -7.9% (95% CI -17.0 to -0.1), Wilcoxon p=0.0862 \| H1: global->collab_sim: MAE 16.00->16.99, improvement -6.1% (95% CI -10.3 to -2.3), Wilcoxon p=0.00458 \| H2: global->collab_sim: MAE 16.00->16.81, improvement -5.1% (95% CI -8.8 to -1.8), Wilcoxon p=0.0184 |
| RQ3 | MAE improvement over independent grows as target-site data shrinks (H1, target sites) | **supported** | improvement by data kept: 100%: +15.3%, 50%: +20.0%, 25%: +26.7%, 10%: +35.3%; change from 100% to 10% = +20.0 pp (95% CI +17.1 to +22.8); monotone=True |
| RQ4 | Collaboration gains fall as similarity falls (borrowing distance up), possibly turning negative | **not supported** | within-stratum rank correlation between borrowing distance and gain = +0.13 (95% CI +0.00 to +0.26, 240 site-runs); negative transfer in 5% of site-runs |
| RQ5 | Performance degrades gracefully across H0-H2 (collaborative never significantly worse than the better of independent/global) | **not supported** | H0 full data, all sites: vs global -7.9% (WORSE) \| H0 25% data, target sites: vs global +1.7% (ok) \| H1 full data, all sites: vs global -6.1% (WORSE) \| H1 25% data, target sites: vs global -7.4% (WORSE) \| H2 full data, all sites: vs global -5.1% (WORSE) \| H2 25% data, target sites: vs global -11.6% (WORSE) |
| RQ6 | Lower RUL error leads to lower total cost for collaborative vs independent, at cost ratios 5/10/20 | **not supported** | all sites, 100% data ratio 5: cost 1.936->1.763 (+9.0%, CI +4.8 to +13.3) \| all sites, 100% data ratio 10: cost 2.132->1.839 (+13.7%, CI +7.8 to +19.5) \| all sites, 100% data ratio 20: cost 2.438->1.992 (+18.3%, CI +9.4 to +26.4) \| target sites, 25% data ratio 5: cost 2.000->1.739 (+13.1%, CI +0.3 to +24.0) \| target sites, 25% data ratio 10: cost 2.156->1.797 (+16.6%, CI -2.2 to +31.6) \| target sites, 25% data ratio 20: cost 2.450->1.915 (+21.8%, CI -8.0 to +42.8) |


## 5. Interpretation

1. **Sharing across sites is clearly valuable.** Cross-site learning generally outperformed independent learning in the reported experiments, and the gain is largest where data is scarcest (RQ1, RQ3).
2. **In this design simple pooling is a very strong baseline.** C-MAPSS engines of different subsets still share the same underlying degradation physics, and the per-condition normalisation makes FD001 and FD002 engines look alike to the model. That leaves little heterogeneity for selective sharing to exploit, so global pooling is hard to beat (RQ2, RQ5).
3. **Similarity weighting showed little measurable advantage over uniform weighting.** The site representation specified in the PRD (statistics of normalised sensors plus slopes, with operating-setting statistics added) barely distinguished engine types, so similarity weights behaved like uniform weights. This is a plausible explanation for the RQ4 result and the near-identical performance of the uniform ablation. Alternative representations remain a direction for future experiments.
4. **Mean simulated costs follow the main error ordering in the reported H1 comparisons.** Cost intervals are wide for small validation sets.

## 6. Limitations

- Simulated turbofan data and artificially constructed sites; heterogeneity is designed, not observed. Results are conditional on this design.
- Site sizes are small (80 training engines in the whole fleet) because H0 must fit inside the 80 non-validation FD001 engines.
- Only two target sites per fleet, so per-site results are noisy. Rounding and the minimum of two engines mean the nominal 10% scenario retains 20% of the original training engines at each target site.
- Normalisation statistics are fitted on the fleet's pooled training engines (a shared calibration). A real site with two engines could not compute these alone. Calibration includes engines later withheld by scarcity; scarcity therefore concerns model fitting, not all sensor access. This is a central simulation, not a privacy-preserving deployment.
- κ, the RUL cap and the first hyperparameter set were selected at or near a grid edge.
- Validation engines are used for κ tuning and again, with cross-fitted thresholds, in the cost simulation, a possible source of optimism of unknown magnitude.
- The RQ3–RQ6 operationalisations (Section 9.5 gives only the general rule) were written in code while the experiment grid was running, after one preliminary seed-0 H1 debugging run had been seen. They were not changed after the full results were in.
- Cost parameters are invented. Quantile intervals are uncalibrated. Averaging component quantiles does not generally yield quantiles of the ensemble distribution. RQ3 tests the endpoint contrast, not strict monotonicity; RQ5 is a degradation screen, not an equivalence test. Engine bootstrap intervals do not capture all dependence induced by shared fitted models or all fleet-generation uncertainty; multiple comparisons are exploratory.

## 7. Deviations from PRD v2.0

1. Test-engine IDs carry a `T` prefix (train and test files both number engines from 1; found as a bug and fixed).
2. The site representation adds operating-setting mean/std (without them per-condition normalisation hides condition differences entirely).
3. "Gradient Boosting" is scikit-learn's histogram implementation, for speed.
4. Cost simulation details beyond the PRD: downtime 10 cycles after a failure and 1 for planned replacement; a replacement triggers when predicted RUL stays at or below h for 3 consecutive cycles; thresholds chosen with 2-fold cross-fitting; "perfect knowledge" replaces one cycle before failure.
5. Not done: FD003/FD004 stretch heterogeneity, hierarchical Weibull model, federated-style training, a second (early-life truncation) scarcity mode. These were "Could" priority.
6. The notebooks are thin, unexecuted wrappers over `src/`; the pipeline lives in `src/` and scripts.

## 8. References

1. Saxena, A., Goebel, K., Simon, D., & Eklund, N. (2008). Damage propagation modeling for aircraft engine run-to-failure simulation. *2008 International Conference on Prognostics and Health Management*. [DOI](https://doi.org/10.1109/PHM.2008.4711414).
2. Dhada, M., Bull, L., Girolami, M., & Parlikad, A. (2025). Collaborative prognosis using a Weibull statistical hierarchical model. *Reliability Engineering & System Safety*, 262, 111110. [DOI](https://doi.org/10.1016/j.ress.2025.111110).
3. Landau, D., de Pater, I., Mitici, M., & Saurabh, N. (2026). Federated learning framework for collaborative remaining useful life prognostics: An aircraft engine case study. *Future Generation Computer Systems*, 174, 107945. [DOI](https://doi.org/10.1016/j.future.2025.107945).
4. Söderkvist Vermelin, W., Mishra, M., Eng, M. P., Andersson, D., & Kyprianidis, K. (2024). Collaborative training of data-driven remaining useful life prediction models using federated learning. *International Journal of Prognostics and Health Management*, 15(2). [DOI](https://doi.org/10.36001/ijphm.2024.v15i2.3821).
5. Al-Dahidi, S., Di Maio, F., Baraldi, P., & Zio, E. (2016). Remaining useful life estimation in heterogeneous fleets working under variable operating conditions. *Reliability Engineering & System Safety*, 156, 109–124. [DOI](https://doi.org/10.1016/j.ress.2016.07.019).

The C-MAPSS dataset and score follow reference 1. References 2–5 informed the research question; the implemented method is a separate predictive ensemble experiment. Dataset citation, license and archive checksums are recorded in [data/README.md](../data/README.md).

## 9. Reproduce

`pip install -r requirements.txt`, place the C-MAPSS `.txt` files in `data/raw/`, then `make reproduce` (runtime varies; Windows experiment grid alone took 75 minutes 25 seconds), `make test`, `make dashboard`.
