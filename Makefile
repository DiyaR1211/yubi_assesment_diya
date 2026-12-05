IMAGE := yubi-p2

.PHONY: run test run-local test-local

run:
	docker build -t $(IMAGE) .
	docker run --rm -v "$(CURDIR)/reports:/app/reports" $(IMAGE)

test:
	docker build -t $(IMAGE) .
	docker run --rm $(IMAGE) python -m pytest -q tests

run-local:
	python -m src.main

test-local:
	python -m pytest -q tests