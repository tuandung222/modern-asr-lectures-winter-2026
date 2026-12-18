# `just` = task runner (install: `uv tool install rust-just`). `just --list` shows recipes.
set dotenv-load := false

default:
    @just --list

# create .venv with core + dev deps (add extras: just setup "hf,serve")
setup extras="serve":
    uv sync --group dev --extra {{extras}}

lint:
    uv run ruff check .
    uv run ruff format --check .

fmt:
    uv run ruff format .
    uv run ruff check --fix .

typecheck:
    uvx ty check src

# fast CPU tests (what CI runs)
test *args:
    uv run pytest -m "not slow" {{args}}

# everything, including small training runs and transformers parity checks
test-all *args:
    uv run pytest {{args}}

# course lab 02: train a tiny Conformer-CTC on synthetic tones (CPU, ~1-2 min)
toy steps="400":
    uv run masr toy-train --steps {{steps}}

bench model="whisper-tiny" dataset="librispeech-test-clean" limit="100":
    uv run masr bench --model {{model}} --dataset {{dataset}} --limit {{limit}}

serve model="whisper-tiny" port="8000":
    uv run masr serve --model {{model}} --port {{port}}

# rebuild notebooks/*.ipynb from notebooks/py/*.py (keeps executed outputs when sources are unchanged)
notebooks:
    uv run python scripts/build_notebooks.py

# execute notebooks in place with the current env (needs nbclient, ipykernel)
run-notebooks *args:
    uv run python scripts/execute_notebooks.py {{args}}
