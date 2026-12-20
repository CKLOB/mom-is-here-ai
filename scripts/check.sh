#!/usr/bin/env bash
# 로컬과 CI가 같은 검사를 돌린다
set -euo pipefail
cd "$(dirname "$0")/.."

uv run ruff check .
uv run ruff format --check .
uv run mypy .
uv run pytest
uv run python -m scripts.export_openapi --check
