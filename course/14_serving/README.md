# 14 · Serving: offline batch & online streaming 🧪

**Code:** [`serve/app.py`](../../src/modern_asr/serve/app.py) · **Tests:** `tests/test_serve.py`

## Offline (throughput)
Sort by duration, batch, run on GPU, write JSONL; for > 100 h use a job queue and shard by file.
Engines with dynamic batching win: vLLM (speech-LLMs, Whisper), NeMo `transcribe` with large batches
(Parakeet RTFx in the thousands), CTranslate2 batched pipelines.

## Online (latency)
`masr serve` exposes:
- `POST /v1/audio/transcriptions`: OpenAI-compatible, so the `openai` SDK, our `remote` backend
  and many tools work unchanged.
- `WS /v1/stream`: PCM16 frames in, `partial`/`final` JSON events out (chapter 09).

It is a teaching server: one lock per model, no batching. For production:
- **vLLM** for Whisper / Qwen3-ASR / Voxtral (continuous batching, OpenAI API, FP8).
- **NVIDIA Riva / NIM / Triton** for Parakeet/Canary with streaming and GPU batching.
- **sherpa-onnx** WebSocket servers for CPU fleets.
- Put a gateway in front (auth, rate limits, request logging without audio/PII).

## Lab
```bash
masr serve -m whisper-large-v3-turbo --port 8000
curl -F file=@talk.wav -F language=vi http://127.0.0.1:8000/v1/audio/transcriptions
masr stream-file talk.wav -l vi
docker build -f docker/Dockerfile -t modern-asr .   # CPU image; see the file for GPU notes
```

## Exercises
1. Load-test REST with 1, 8, 32 concurrent clients: where does latency explode, and why (the lock)?
2. Replace the per-model lock with a micro-batcher (collect requests for 20 ms, batch them).
3. Run the same benchmark against vLLM serving Whisper turbo; compare p50/p95 latency.
