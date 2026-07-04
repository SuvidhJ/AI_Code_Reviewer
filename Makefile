.PHONY: install test lint demo api docker compose-up clean

install:
	python3 -m venv .venv && .venv/bin/pip install -U pip && .venv/bin/pip install -e '.[dev]'

test:
	.venv/bin/python -m pytest tests/

lint:
	.venv/bin/ruff check src tests

demo:
	.venv/bin/python -m argus.cli demo

api:
	.venv/bin/uvicorn argus.api.server:app --reload --port 8000

docker:
	docker build -t argus-review:latest .

compose-up:
	docker compose up --build

clean:
	rm -rf data .pytest_cache .ruff_cache
