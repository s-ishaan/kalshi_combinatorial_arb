.PHONY: help test replay live benchmark demo

# Use the repo's virtual environment if it exists, else the system python3.
PYTHON := $(shell [ -x .venv/bin/python ] && echo .venv/bin/python || echo python3)

help:
	@echo "Available commands:"
	@echo "  make demo       - Run the tests, synthetic fixture replay, benchmark and live scanner"
	@echo "  make test       - Run the unit tests"
	@echo "  make replay     - Replay the synthetic fixture of 1-minute snapshots"
	@echo "  make benchmark  - Run the synthetic FOMC benchmark and capacity curve"
	@echo "  make live       - Scan open Kalshi events (public API, read-only)"

test:
	$(PYTHON) -m unittest discover -s tests -p "test_*.py" -v

replay:
	$(PYTHON) main.py --mode replay

benchmark:
	$(PYTHON) main.py --mode benchmark

live:
	$(PYTHON) main.py --mode live

demo:
	./run.sh
