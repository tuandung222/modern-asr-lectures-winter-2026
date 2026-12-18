# 08 · Speech-LLMs: encoder + adapter + LLM decoder

**Code:** `remote` backend (talk to vLLM / `qwen-asr-serve`), [`configs/models.yaml`](../../src/modern_asr/configs/models.yaml)

## Concepts
- **Recipe**: audio encoder (Whisper-style, Conformer, or custom) → **adapter** (downsample + project,
  e.g. 12.5-25 Hz tokens into the LLM embedding space) → pretrained text **LLM** that decodes the
  transcript autoregressively.
- **2026 open models**: Qwen3-ASR 0.6B/1.7B (Jan 2026, streaming + offline in one model, forced aligner),
  IBM Granite Speech 4.1 2B (+ Plus with speakers/word timestamps, + NAR editing variant),
  Cohere Transcribe (AED; Transcribe 2 2B/450M), Mistral Voxtral (Mini 3B; Mini 4B Realtime, Feb 2026),
  NVIDIA Canary-Qwen (SALM), Microsoft VibeVoice-ASR (long-form, speaker-attributed, streaming).
- **Why they top leaderboards**: LLM priors fix language-level errors (names, numbers, grammar),
  context can be given as a text prompt (glossary, previous turn), multilingual/translation for free.
- **Costs**: autoregressive decoding on a 0.5-8B LLM is slower than CTC/TDT; hallucination is
  possible; timestamps need extra machinery (forced aligner, CTC heads).
- **Serving**: vLLM supports several of these with an OpenAI-compatible
  `/v1/audio/transcriptions` endpoint, continuous batching and FP8 (chapters 13-14).

## Lab (1 GPU)
```bash
# terminal 1: serve Qwen3-ASR with vLLM (see the model card / qwen-asr README for the exact command)
pip install "qwen-asr[vllm]" && qwen-asr-serve Qwen/Qwen3-ASR-1.7B --port 8001
# terminal 2: benchmark it through the OpenAI-compatible backend
masr bench -m qwen3-asr-1.7b -d fleurs-vi --limit 200
masr bench -m whisper-large-v3-turbo -d fleurs-vi --limit 200
```

## Exercises
1. Put 20 domain terms in the prompt (if the model supports context). Measure term recall vs WER.
2. Compare RTFx of Qwen3-ASR-0.6B vs Parakeet-TDT on the same GPU at batch 1 and batch 64.
3. Find a hallucination: feed noise or music. How does each family fail?
