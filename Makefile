.PHONY: install dev test lint typecheck demo benchmark clean

install:
	pip install -e .

dev:
	pip install -e ".[dev,demo]"

test:
	pytest -q

lint:
	ruff check src tests experiments demo

typecheck:
	mypy src/neuro_continuum

demo:
	streamlit run demo/app.py

benchmark:
	python experiments/benchmark.py --config configs/default.yaml --output benchmarks/

clean:
	rm -rf build dist *.egg-info .pytest_cache .ruff_cache .mypy_cache
	find . -type d -name __pycache__ -exec rm -rf {} +
