set shell := ["bash", "-uc"]
set positional-arguments

# List the root lifecycle commands.
default:
    @just --list

setup:
    rustup toolchain install nightly-2025-10-24 --profile minimal
    uv python install "$(cat .python-version)"
    uv sync --locked --all-packages

# With no paths, use the maintained Python trees and the complexity checker.
fmt *paths:
    if [ "$#" -eq 0 ]; then set -- tests libs/*/src libs/*/tests scripts; fi; uv run --locked --all-packages ruff format "$@"
    if [ "$#" -eq 0 ]; then set -- tests libs/*/src libs/*/tests scripts; fi; uv run --locked --all-packages ruff check --fix "$@"

fmt-check *paths:
    if [ "$#" -eq 0 ]; then set -- tests libs/*/src libs/*/tests scripts; fi; uv run --locked --all-packages ruff format --check "$@"

lint *paths:
    if [ "$#" -eq 0 ]; then set -- tests libs/*/src libs/*/tests scripts; fi; uv run --locked --all-packages ruff check "$@"

# With no arguments, check the configured workspace.
typecheck *args:
    uv run --locked --all-packages pyrefly check "$@"

# Delegate the standard suite and coverage gates to tests/justfile.
test workers="4":
    just --justfile tests/justfile test "$1"

# Check all maintained Python/C/C++ functions against reviewed metric allowances.
complexity:
    uv run --locked --all-packages python scripts/check_complexity.py

check: fmt-check lint complexity typecheck test

build:
    uv build --all-packages

# Run bounded examples and validation scripts in the locked workspace.
python +args:
    uv run --locked --all-packages python "$@"

# Resolve declared dependency changes without hand-editing the lockfile.
lock:
    uv lock
