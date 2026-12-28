# Windows reproduction and audit

The project owner ran the full pipeline on Windows with Python 3.12: 120 runs, 65,520 prediction rows, 40 tests passed before this patch. All six hypothesis outcomes matched the bundled results. Of 23 CSV/Parquet files, 13 matched exactly, five were numerically equivalent (rtol 1e-6, atol 1e-8), and five were flagged. No structure mismatches. The only flagged prediction column was global_linear (maximum absolute difference 0.001236 cycles); timing columns differed as expected. Maximum validation SCORE upper-bound difference was 0.14718243. The exact cause of numerical variation is unverified.

## Scope and limitations
- Shared normalization is fitted before scarcity; withheld engines inform calibration, not model fitting. Strict scarcity would require a new experiment.
- Cost simulations use validation trajectories also used for kappa selection; cross-fitting thresholds does not remove that dependence.
- RQ3 is an endpoint contrast; RQ5 is not an equivalence test. RQ3–RQ6 rules followed a preliminary run. Multiple comparisons are exploratory.
- Nominal 80% intervals under-cover and are not safety bounds.
- The five literature references now have verified bibliographic records. The original download URL/date remain unknown; the supplied archive matches the NASA Zenodo record by MD5. Notebooks are unexecuted wrappers.

## Patch scope
Dashboard display fixes, method-specific maintenance windows, documentation, ignore rules and deprecation cleanup. No training code, configs, numerical hypothesis rules or results changed. Existing hypothesis CSV wording remains historical; consult this note for interpretation.

## Post-patch verification
Windows: all 40 tests passed in 52.89 seconds. Visual review confirmed the display corrections. Method-specific windows are implemented on Fleet Overview; Maintenance Planning uses collaborative predictions only. Interactive method switching on Fleet Overview has not yet been manually verified.

## Publication clarification

The scarcity settings in the saved artifacts are nominal fractions. Each target site begins with 10 training engines. The actual retained counts for the 100%, 50%, 25% and 10% settings are 10, 5, 3 and 2 respectively, due to rounding and the two-engine minimum. This changes the interpretation of the 35.3% improvement, while the prediction values and hypothesis outcomes remain as reproduced. Archived graphs and tables retain their nominal scenario labels.

Final Windows regression test before publication: 40 passed in 42.70 seconds.

Publication patch: all 40 tests passed in 16.67 seconds on Linux with Python 3.12, pinned dependencies, the original dataset, and the bundled results.
