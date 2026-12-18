PY ?= python3

.PHONY: reproduce tune experiments cost analyze dashboard-data test dashboard clean-results

# One command: raw data -> tuned config -> experiments -> cost simulation -> metrics/figures -> dashboard data
reproduce: tune experiments cost analyze dashboard-data

tune:
	$(PY) scripts/tune.py

experiments:
	$(PY) scripts/run_experiments.py

cost:
	$(PY) scripts/run_cost_experiment.py

analyze:
	$(PY) scripts/analyze_results.py

dashboard-data:
	$(PY) scripts/build_dashboard_data.py

test:
	$(PY) -m pytest -q

dashboard:
	streamlit run dashboard/app.py

clean-results:
	rm -rf results/predictions results/metrics results/figures results/dashboard results/experiment_logs configs/tuned.yaml
