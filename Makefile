PYTHON ?= python3.11
VENV := .venv
P := $(VENV)/bin/$(PYTHON)
IMAGE ?= mlops-vision-service:dev


remove:
	rm -rf $(VENV) 
lock:
	uv lock
install:
	uv venv --python $(PYTHON)
	$(P) -m ensurepip --upgrade
	$(P) -m pip install -U pip
	$(P) -m pip install -e ".[dev]"
	uv lock

py:
	$(P)

run-env:
	. $(VENV)/bin/activate || true

sync:
	uv sync --frozen --all-groups

run-api:
	$(VENV)/bin/uvicorn intelligent_docs_rag.api:app --host 0.0.0.0 --port 8000 --reload

ingest:
	$(P) src/intelligent_docs_rag/ingestion.py
