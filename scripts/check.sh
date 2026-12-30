#!/usr/bin/env bash
# Every check CI runs. Usage: scripts/check.sh
set -euo pipefail
cd "$(dirname "$0")/.."
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked mypy
uv run --locked pytest -n auto --cov --cov-report=term-missing
