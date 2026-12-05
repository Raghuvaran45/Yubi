.PHONY: run test benchmark tournament clean

PYTHON := $(shell if [ -x .venv/bin/python ]; then echo .venv/bin/python; else echo python3; fi)
PYTEST := $(shell if [ -x .venv/bin/pytest ]; then echo .venv/bin/pytest; else echo pytest; fi)
export PYTHONPATH := src
export MPLBACKEND := Agg

run:
	$(PYTHON) -m market_maker.main --config config/default.yaml --output-dir results

test:
	$(PYTEST) -q

benchmark:
	$(PYTHON) scripts/generate_report.py --config config/default.yaml --output-dir results

tournament:
	$(PYTHON) scripts/run_tournament.py --config config/default.yaml --output results/tournament.csv

clean:
	rm -f results/*.csv results/*.json results/*.png
	rm -rf .pytest_cache .hypothesis __pycache__ src/market_maker/__pycache__ tests/__pycache__
