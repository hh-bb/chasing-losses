PY ?= python

all: site

data/sessions.parquet: src/generate.py
	$(PY) src/generate.py

clean:
	rm -rf data figures/*.png

features: data/sessions.parquet
	$(PY) src/model.py

site: features
	$(PY) src/site.py
