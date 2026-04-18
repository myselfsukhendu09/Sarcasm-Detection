.PHONY: setup install train dashboard lint clean eda augment tune

setup:
	python -m scripts.setup_dataset

install:
	pip install -e .

train:
	python -m scripts.train

dashboard:
	streamlit run app/app.py

lint:
	ruff check .

eda:
	python -m scripts.eda

augment:
	python -m scripts.augment_data

tune:
	python -m scripts.tune_hyperparams

clean:
	rm -rf `find . -type d -name "__pycache__"`
	rm -rf .ruff_cache
	rm -rf sarcasm_detection.egg-info
