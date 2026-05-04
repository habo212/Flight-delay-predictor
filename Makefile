.PHONY: help setup smoke data train evaluate report clean test lint

PYTHON ?= python3
PIP ?= pip

help:
	@echo "Targets:"
	@echo "  setup     Install Python dependencies"
	@echo "  smoke     Run end-to-end smoke test on synthetic data (~30s)"
	@echo "  data      Download BTS + FAA registry CSVs (~2-3 GB)"
	@echo "  train     Train all models with hyperparameter search"
	@echo "  evaluate  Threshold sweep, SHAP, EU transfer validation"
	@echo "  report    Render final notebook to HTML/PDF"
	@echo "  test      Run pytest"
	@echo "  clean     Remove caches and build artefacts"

setup:
	$(PIP) install -r requirements.txt

smoke:
	$(PYTHON) scripts/smoke_test.py

data:
	$(PYTHON) scripts/download_bts.py --years 2018 2019 2020 2021 2022 2023 2024
	$(PYTHON) scripts/download_faa.py

train:
	jupyter nbconvert --to notebook --execute --inplace notebooks/03_modeling.ipynb
	jupyter nbconvert --to notebook --execute --inplace notebooks/04_threshold_optimization.ipynb

evaluate:
	jupyter nbconvert --to notebook --execute --inplace notebooks/05_interpretation_shap.ipynb
	jupyter nbconvert --to notebook --execute --inplace notebooks/06_eu_transfer_validation.ipynb

report:
	jupyter nbconvert --to notebook --execute --inplace notebooks/99_final_pipeline.ipynb
	jupyter nbconvert --to html notebooks/99_final_pipeline.ipynb --output-dir reports/build/

test:
	pytest tests/ -v

clean:
	rm -rf __pycache__ .pytest_cache .mypy_cache .ruff_cache
	rm -rf data/interim/* data/processed/* data/cache/*
	rm -rf reports/build/
	find . -name "*.pyc" -delete
	find . -name "__pycache__" -type d -exec rm -rf {} +
