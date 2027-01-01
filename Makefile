PYTHON ?= python3
VENV := .venv
BIN := $(VENV)/bin

.PHONY: setup download analysis notebook clean

setup:
	$(PYTHON) -m venv $(VENV)
	$(BIN)/pip install -U pip
	$(BIN)/pip install -r requirements.txt

download:
	$(BIN)/python scripts/download_kang.py

analysis: download
	$(BIN)/python scripts/run_analysis.py

notebook:
	$(BIN)/jupyter nbconvert --to notebook --execute notebooks/analysis.ipynb --output analysis.ipynb --ExecutePreprocessor.timeout=3600

clean:
	rm -rf data/raw data/*.h5ad results
