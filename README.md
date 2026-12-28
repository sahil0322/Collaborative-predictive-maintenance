# Collaborative Intelligence for Predictive Maintenance

A research prototype for remaining useful life (RUL) prediction across industrial asset fleets. It investigates whether sites with limited training histories benefit from borrowing predictions from other sites, using NASA C-MAPSS FD001 and FD002 engines grouped into simulated sites.

## Key results

- **35.3% lower MAE** than independent learning in the most data-scarce H1 scenario (2 of 10 training engines per target site; 27.68 → 17.91 cycles).
- **120 fleet-scenario runs** across three heterogeneity levels, ten seeds and four nominal data-retention levels.
- **40/40 automated tests passed** on Windows with Python 3.12.
- Two of six research hypotheses supported; all six outcomes reproduced on Windows.

Mean absolute error at full training-data retention, evaluated on H1 target sites using capped RUL:

| Method | MAE (cycles) |
|---|---:|
| Independent | 20.56 |
| Cluster sharing | 18.16 |
| Uniform collaboration | 17.43 |
| Similarity-weighted collaboration | 17.40 |
| Centralized global | 16.27 |

Collaboration improves on isolated local models, especially under scarcity, but global pooling remains stronger in this setting. Similarity weighting offers little additional benefit over uniform collaboration.

## Methodology

Engine-level training and validation splits precede preprocessing. Operating-condition normalization is fitted on the full training fleet, and features use current and preceding sensor readings. Evaluation uses the official held-out test trajectories. Histogram gradient boosting models are trained locally and centrally. The collaborative predictor combines local predictions with similarity-weighted donor predictions; local trust is `n / (n + kappa)`, where `n` is the retained local training-engine count. Evaluation includes MAE, RMSE, asymmetric C-MAPSS score, bootstrap intervals and illustrative maintenance policies.

## Dashboard

**Fleet overview** — engine health and maintenance priorities.

![Fleet overview](docs/screenshots/fleet-overview.webp)

**Collaborative intelligence** — donor weights, local trust and site similarity.

![Collaborative intelligence](docs/screenshots/collaborative-intelligence.webp)

**Data scarcity** — comparison of prediction methods as local model-training data decreases. The plot uses nominal retention settings of 100%, 50%, 25% and 10%; rounding and the two-engine minimum yield actual retention of 100%, 50%, 30% and 20% at each target site.

![Scarcity curves](docs/screenshots/scarcity-curves.webp)

## Run locally

Python 3.12 is recommended. From the repository root on Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py
```
Once launched, open http://localhost:8501 in your browser to access the dashboard.

Precomputed demonstration results are included in `results/`, so the dashboard can launch immediately after installation. For full reproduction, obtain the C-MAPSS files described in [dataset provenance](data/README.md), extract the six FD001/FD002 train, test and RUL text files into `data/raw/`, then run:

```powershell
$env:OMP_NUM_THREADS = "1"
.\.venv\Scripts\python.exe scripts/tune.py
.\.venv\Scripts\python.exe scripts/run_experiments.py --force
.\.venv\Scripts\python.exe scripts/run_cost_experiment.py
.\.venv\Scripts\python.exe scripts/analyze_results.py
.\.venv\Scripts\python.exe scripts/build_dashboard_data.py
.\.venv\Scripts\python.exe -m pytest -q
```

On systems with Make, `make reproduce`, `make test` and `make dashboard` provide equivalent entry points (the experiment target may reuse cached runs). The Windows experiment grid took approximately 75 minutes; other stages add runtime.

## Scope and limitations

This is a centralized simulation, not a federated or industrially validated system. Shared normalization precedes scarcity; cost estimates use illustrative parameters and validation trajectories also used for tuning. Nominal uncertainty intervals under-cover and are not safety bounds. RQ3–RQ6 decision rules followed a preliminary run. Numerical reproduction was close but not byte-identical.

See the [research report](reports/research_report.md), [reproduction audit](docs/reproduction_audit.md) and [dataset provenance](data/README.md) for details. Additional dashboard views are in `docs/screenshots/`.

## Data attribution and license

The original software is available under the [MIT License](LICENSE). NASA Ames PCoE's C-MAPSS dataset is available from [Zenodo (DOI: 10.5281/zenodo.15346912)](https://doi.org/10.5281/zenodo.15346912) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The project groups engines into simulated sites, normalizes sensors, and generates predictions, metrics and visualizations using those data. See [dataset provenance](data/README.md) and the [results notice](results/NOTICE.md) for attribution and scope.
