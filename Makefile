PYTHON ?= .venv/bin/python

.PHONY: test check report data train evaluate web

test:
	$(PYTHON) -m cobot test

check:
	$(PYTHON) -m ruff check cobot tests --select E9,F63,F7,F82
	$(PYTHON) -m mypy cobot --ignore-missing-imports
	$(PYTHON) -m cobot verify-splits
	$(PYTHON) -m cobot audit-records --complete
	$(PYTHON) -m cobot report --check
	$(PYTHON) -m cobot figures --check
	$(PYTHON) -m cobot timing-report --check
	$(PYTHON) -m cobot check-assets --complete
	$(PYTHON) -m cobot verify-audit

report:
	$(PYTHON) -m cobot report

data:
	$(PYTHON) -m cobot data push --images
	$(PYTHON) -m cobot data insert
	$(PYTHON) -m cobot convert-data push
	$(PYTHON) -m cobot convert-data insert

train:
	$(PYTHON) -m cobot train-matrix

evaluate:
	$(PYTHON) -m cobot evaluate-matrix

web:
	npm --prefix web ci
	npm --prefix web run build
