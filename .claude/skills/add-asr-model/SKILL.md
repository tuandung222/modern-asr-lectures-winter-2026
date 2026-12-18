---
name: add-asr-model
description: Add a new ASR model or inference engine to modern-asr (registry entry or backend adapter), with a smoke test and an honest verified flag. Use when asked to support, add, or try a new speech recognition model.
---

# Add an ASR model

1. **Can an existing backend run it?** (`src/modern_asr/backends/engines.py`)
   - transformers pipeline works → `backend: hf` (add `trust_remote_code: true` only if the card requires it).
   - Whisper via CTranslate2 → `faster_whisper`. NeMo `.nemo` / `nvidia/*` → `nemo`.
   - ONNX export for sherpa-onnx → `sherpa` with `factory` + `kwargs`.
   - Served by vLLM or any OpenAI-compatible server → `remote` with `base_url`.
2. **If yes**: add an entry to `src/modern_asr/configs/models.yaml` with `family, params, languages,
   streaming, license, released, notes` and `verified: false`. Cite the model card in `notes`.
3. **If no**: add a `BaseTranscriber` subclass in `engines.py`:
   - set `name`, import the engine inside `__init__`, implement `_run(audio, language) -> Transcript`;
   - register it in `ENGINES`; add the optional dependency as a new extra in `pyproject.toml`;
   - keep it ≤ ~40 lines; no global state.
4. **Smoke test** (needs the extra + weights; don't run on a busy GPU without picking a free one):
   `uv run masr transcribe <short.wav> -m <key>` then
   `uv run masr bench -m <key> -d librispeech-test-clean --limit 20` (and `fleurs-vi` if it supports VI).
5. Only if the bench ran: set `verified: true` and report WER, RTFx, GPU, batch size and date.
6. Run `uv run pytest -m "not slow"` and `uv run ruff check .` before finishing.
