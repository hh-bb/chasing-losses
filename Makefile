PY ?= python

all: data/sessions.parquet

data/sessions.parquet: src/generate.py
	$(PY) src/generate.py

clean:
	rm -rf data figures/*.png
