# AGENTS.md

Instructions for coding agents (Claude Code, Codex, Gemini, Cursor...) working in this repo.
_Last updated: 2026-12-18 22:30 (GMT+7)_

## What this repo is
A course + library for modern ASR. Two kinds of code live side by side:
- **from-scratch teaching code** (`audio/features.py`, `losses/`, `decoding/`, `models/`, `metrics/`):
  readable first, tested for numerical parity with a reference implementation;
- **integration code** (`backends/`, `streaming/`, `serve/`, `bench/`): thin adapters around real engines.

## Commands
```bash
uv sync --group dev --extra serve     # env (add --extra hf / nemo / sherpa / faster-whisper as needed)
uv run pytest -m "not slow"           # fast tests: run before every commit
uv run pytest                         # + slow tests (tiny training, transformers parity)
uv run ruff check . && uv run ruff format --check .
uvx ty check src                      # advisory
uv run masr --help
```

## Layout
- `src/modern_asr/backends/engines.py`: one class per engine, all implement `Transcriber`
  (`transcribe(audio_16k_float32, language=None) -> Transcript`). Heavy imports go inside `__init__`.
- `src/modern_asr/configs/models.yaml`, `datasets.yaml`: registries. Ad-hoc refs: `"<backend>:<model_id>"`.
- `course/NN_topic/README.md`: chapter text. Link to code by repo path; keep chapters runnable.
- `docs/`: landscape and language notes; every document starts with a dated "Last updated" line.

## Conventions
- Python ≥ 3.11, type hints, `from __future__ import annotations`, ruff line length 100.
- From-scratch code must stay readable: loops over time are fine; add a test against the library
  twin (torch / transformers / jiwer / brute force) for every new algorithm.
- New model: add a YAML entry with `verified: false`; flip to `true` only after `masr bench` ran it
  here, and put the run's numbers and date in the PR description.
- Claims about models (dates, sizes, WER) in docs need a source link and a date.
- Tests must pass on CPU without network; mark others `@pytest.mark.slow` / `@pytest.mark.network`.

## Safety rules (hard)
- Never commit audio, datasets, model weights, `runs/` outputs or secrets. `.gitignore` and the
  gitleaks pre-commit hook enforce most of this; don't bypass them.
- Never put tokens in code, YAML, command lines, logs or notebooks. Backends read keys from env var
  *names* (`api_key_env`) at call time.
- On shared GPU servers: check `nvidia-smi` and use a free GPU via `CUDA_VISIBLE_DEVICES`; limit CPU
  threads (`OMP_NUM_THREADS`); stream datasets instead of downloading; keep caches on the large
  volume; don't touch other users' processes or files.
- Long jobs (training, full benchmarks) run in the background (tmux / job runner), not in a blocking
  shell call.

## Skills
- `.claude/skills/add-asr-model/SKILL.md`: add a model or engine.
- `.claude/skills/run-benchmark/SKILL.md`: run and report a benchmark.
