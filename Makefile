.PHONY: help install format lint style typecheck test check

PYTHON_VERSION ?= 3.13

help:
	@echo "make install    Install the package and its development tools"
	@echo "make style      Format and lint"
	@echo "make typecheck  Type-check"
	@echo "make test       Run the tests"
	@echo "make check      Everything CI runs, without changing files"

install:
	uv sync --python $(PYTHON_VERSION) --extra dev

format:
	uv run ruff format .

lint:
	uv run ruff check --fix .

style: format lint

typecheck:
	uv run pyright

test:
	uv run pytest

check:
	uv run ruff format --check .
	uv run ruff check .
	uv run pyright
	uv run pytest
