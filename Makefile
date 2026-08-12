.PHONY: all install test validate baseline monte-carlo impact benchmark analysis figures clean

PYTHON ?= python3
SEEDS ?= 400

## Reproduce every table and figure in results/ from scratch.
all: validate baseline monte-carlo impact benchmark analysis figures

install:
	$(PYTHON) -m pip install -e ".[dev]"

test:
	$(PYTHON) -m pytest -q

validate:
	$(PYTHON) experiments/validate_model.py

baseline:
	$(PYTHON) experiments/baseline.py

monte-carlo:
	$(PYTHON) experiments/monte_carlo.py --seeds $(SEEDS)

impact:
	$(PYTHON) experiments/impact_sweep.py

benchmark:
	$(PYTHON) experiments/benchmark.py --profile

analysis:
	$(PYTHON) analysis/statistics.py

figures:
	$(PYTHON) analysis/plots.py

clean:
	rm -f results/tables/*.csv results/tables/*.txt results/figures/*.png
