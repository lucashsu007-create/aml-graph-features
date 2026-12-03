PY := uv run python

.PHONY: setup data features train eval leakage errors all test clean-cache site

setup:
	uv sync

data:
	$(PY) run.py data

features:
	$(PY) run.py features

train:
	$(PY) run.py train

eval:
	$(PY) run.py eval

leakage:
	$(PY) run.py leakage

errors:
	$(PY) run.py errors

all:
	$(PY) run.py all

test:
	uv run pytest

clean-cache:
	rm -rf data/interim/*

# export the study page for lucas-hsu.com: make site OUT=<site>/public/aml-graph
site:
	$(PY) tools/export_site.py $(OUT)
