# modern-asr · lectures, winter 2026

**Learn modern speech recognition by building it, measuring it and serving it.**
From log-mels and CTC written by hand to 2026 speech-LLMs, streaming, quantization and an
OpenAI-compatible server. English + Vietnamese. ([Tiếng Việt](README.vi.md))

_Last updated: 2026-12-18 22:30 (GMT+7)_

```
            ┌──────────── learn (from scratch, tested against PyTorch/transformers) ───────────┐
audio ──► features ──► encoder (Conformer) ──► CTC / RNN-T loss ──► beam search + LM ──► text
            └──────────── use (real SOTA models behind one interface) ────────────────────────┘
Whisper · PhoWhisper · Parakeet/Canary (NeMo) · Qwen3-ASR · Granite Speech · sherpa-onnx · vLLM
            └──────────── ship ── bench (WER/CER/RTFx) · streaming · REST + WebSocket server ──┘
```

## Quick start

```bash
uv sync --group dev --extra serve            # or: just setup
uv run pytest -m "not slow"                  # fast tests, < 1 min on CPU
uv run masr toy-train --steps 400            # train a Conformer-CTC on your laptop CPU
uv sync --extra hf                           # real models + streamed datasets
uv run masr bench -m whisper-tiny -d librispeech-test-clean --limit 100
uv run masr serve -m whisper-large-v3-turbo  # OpenAI-compatible REST + WebSocket streaming
uv run masr stream-file talk.wav -l vi       # watch partials and finals arrive
```

## What's inside

| Path | What |
|---|---|
| [`course/`](course/README.md) | 17 lectures: notes → code → lab → exercises |
| [`notebooks/`](notebooks/) | one Colab notebook per lecture, pre-executed (sources in `notebooks/py/`) |
| `src/modern_asr/audio` | resampling, STFT, mel filterbank, Whisper-exact log-mel, SpecAugment |
| `src/modern_asr/losses` | CTC and RNN-T losses from scratch (match PyTorch / brute force) |
| `src/modern_asr/decoding` | greedy + prefix beam search with LM shallow fusion |
| `src/modern_asr/models` | readable Conformer-CTC with chunked (streaming) attention |
| `src/modern_asr/backends` | one `Transcriber` protocol: hf, faster-whisper, NeMo, sherpa-onnx, remote (vLLM/OpenAI-compatible) |
| `src/modern_asr/streaming` | energy VAD, endpointing, LocalAgreement, backend-agnostic streaming session |
| `src/modern_asr/serve` | FastAPI: `/v1/audio/transcriptions` + `/v1/stream` WebSocket |
| `src/modern_asr/bench` | WER / CER / RTFx on Hub datasets, streamed (no big downloads) |
| `src/modern_asr/text` | EN + VI normalization (NFC, tone placement `hòa`/`hoà`) |
| [`docs/landscape-2026.md`](docs/landscape-2026.md) | who's who of ASR models in late 2026, with sources |
| [`docs/vietnamese.md`](docs/vietnamese.md) | Vietnamese data, traps, benchmark checklist |
| `AGENTS.md`, `.claude/skills/` | instructions so coding agents can extend the repo safely |

## Design choices (the "winter 2026" stack)
- **uv** for environments and lockfiles; **ruff** for lint + format; **ty** for types (advisory);
  **pytest**; **just** as task runner; **pre-commit** with **gitleaks** (no tokens in git, ever).
- **Agent-friendly**: `AGENTS.md` (+ `CLAUDE.md` pointer) documents commands, layout, conventions
  and safety rules; skills for the two most common tasks (add a model, run a benchmark).
- **One interface, many engines**: every model is a `Transcriber`, so bench/stream/serve code never
  changes when a new SOTA model ships; add a YAML entry or a 30-line adapter.
- **Small footprint**: datasets are streamed, tests run on CPU, heavy engines are optional extras.
- **Honest registry**: `verified: true` only after this repo actually benchmarked a model.

## License
Apache-2.0 for the code. Models and datasets keep their own licenses: check each card.
