PY ?= python3
VENV := .venv
BIN := $(VENV)/bin

.PHONY: setup run test data clean

setup:
	$(PY) -m venv $(VENV)
	$(BIN)/pip install --upgrade pip
	$(BIN)/pip install -e ".[dev]"

run:
	$(BIN)/python -m gasweather run

test:
	$(BIN)/python -m pytest

data:
	$(BIN)/python -m gasweather download-weather
	$(BIN)/python -m gasweather download-prices

clean:
	rm -rf $(VENV) *.egg-info src/*.egg-info .pytest_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
