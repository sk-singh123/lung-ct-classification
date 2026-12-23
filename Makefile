.PHONY: help install dev test lint format app serve figures clean
PY ?= python

help:
	@echo "install  - install the package + app extras"
	@echo "dev      - install dev/test tooling"
	@echo "test     - run the test suite"
	@echo "lint     - ruff check"
	@echo "format   - ruff format + import fixes"
	@echo "app      - launch the Streamlit app"
	@echo "serve    - launch the FastAPI inference service"
	@echo "figures  - rebuild README charts from saved metrics"

install:
	$(PY) -m pip install -e ".[app]"

dev:
	$(PY) -m pip install -e ".[dev,serve,onnx]"

test:
	$(PY) -m pytest -q

lint:
	$(PY) -m ruff check .

format:
	$(PY) -m ruff check --fix .

app:
	$(PY) -m streamlit run app.py

serve:
	$(PY) -m uvicorn serve:app --host 0.0.0.0 --port 8000

figures:
	$(PY) scripts/plot_results.py

clean:
	rm -rf .pytest_cache .ruff_cache **/__pycache__
