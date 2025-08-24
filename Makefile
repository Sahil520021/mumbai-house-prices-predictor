.PHONY: install format test eda train serve app clean

install:
	pip install -r requirements.txt

format:
	ruff check . --fix
	black .

test:
	pytest -q

eda:
	jupyter lab

train:
	python -m src.train --csv data/clean/mumbai_clean.csv

serve:
	uvicorn src.serve:app --reload --port 8000

app:
	streamlit run app/webui/Home.py

clean:
	rm -rf __pycache__
	rm -rf .pytest_cache
	rm -rf .ruff_cache
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete

docker-build:
	docker build -t mumbai-prices .

docker-run:
	docker-compose up --build

docker-stop:
	docker-compose down
