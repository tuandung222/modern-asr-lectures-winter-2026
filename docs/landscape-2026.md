# ASR model landscape, late 2026

_Snapshot: 2026-12-18 22:30 (GMT+7). Compiled from model cards, release posts and secondary
coverage; nothing here has been re-measured unless `verified: true` in
[`configs/models.yaml`](../src/modern_asr/configs/models.yaml). Leaderboards move monthly: check them._

## Families at a glance

| Family | Examples (open weights) | Strength | Weakness |
|---|---|---|---|
| AED (Whisper-style) | Whisper large-v3 / turbo, PhoWhisper, Cohere Transcribe, Canary | punctuation, multilingual, robust | autoregressive decoder cost, hallucinations, 30 s windows |
| Transducer / CTC | Parakeet TDT/CTC, Nemotron 3.5 ASR, Zipformer | speed (RTFx 1000s), streaming, monotonic | weaker implicit LM, needs biasing for rare words |
| Speech-LLM | Qwen3-ASR, Granite Speech 4.1, Voxtral, Canary-Qwen, VibeVoice-ASR | best accuracy, context prompts, long-form | slower, larger, possible hallucination |
| Edge | Moonshine, sherpa-onnx Zipformer/Paraformer/SenseVoice, whisper.cpp | CPU/mobile, low latency | accuracy ceiling |

## Notable 2026 releases

| Model | Date | Size | Notes |
|---|---|---|---|
| Qwen3-ASR 0.6B / 1.7B + ForcedAligner 0.6B | 2026-01 | 0.6-1.7B | streaming + offline in one model; vLLM serving; 1.7B reported SOTA among open models at release |
| Voxtral Mini 4B Realtime (Mistral) | 2026-02 | 4B | streaming speech-LLM |
| Nemotron Speech Streaming EN 0.6B (NVIDIA) | 2026-03 | 0.6B | English streaming |
| Cohere Transcribe 03-2026 | 2026-03 | 2B | Apache-2.0; #1 on the Open ASR Leaderboard at release; later Transcribe 2 (2B + 450M Nano) and an Arabic fine-tune |
| Granite Speech 4.1 2B / Plus / NAR (IBM) | 2026-04 | 2B | Apache-2.0; Plus = speakers + word timestamps; NAR = non-autoregressive editing |
| Nemotron 3.5 ASR (NVIDIA) | 2026-06 | 0.6B | cache-aware streaming, 40 language-locales, 80 ms-1.12 s latency set at inference, OpenMDW-1.1 |
| VibeVoice-ASR-Streaming (Microsoft) | 2026-09 | 1.5B / 7B | long-form, speaker-attributed, timestamps |

Still-relevant earlier baselines: Whisper large-v3-turbo (2024-10), Parakeet-TDT-0.6B-v3 (2025-08,
throughput leader, 25 European languages), Canary-1B-flash (2025-03), Voxtral Mini 3B (2025-07),
Kyutai STT (2025), Moonshine (2024-10), Omnilingual ASR (Meta, 2025, 1,600+ languages).

## Leaderboard status (unverified, read with care)
- Mid-2026 snapshots put Granite Speech 4.1 2B and Cohere Transcribe at ~5.3-5.4% average English WER.
- An October 2026 guide reports Qwen3-ASR-1.7B at 5.40% on the English track.
- Late-November 2026 coverage lists an ensemble ("Ishiki-ASR-1.0", 5.02%), Nemotron 3.5 Transcribe
  (6.13%) and Qwen3-ASR 1.7B (6.15%); some aggregators list models (ARK-ASR-3B, MOSS-Transcribe)
  that we could not corroborate. **Check the Hugging Face Open ASR Leaderboard directly.**

## Vietnamese
No single independent 2026 VI leaderboard was found. Candidates: PhoWhisper (VinAI), Whisper turbo,
Qwen3-ASR (multilingual incl. VI per card), VietASR (SSL, self-reported), community Whisper fine-tunes,
Zipformer transducers for CPU. See [vietnamese.md](vietnamese.md) and benchmark them yourself with
`masr bench -d fleurs-vi`.

## Sources
- Open ASR Leaderboard paper: https://arxiv.org/html/2510.06961v1
- Open ASR Leaderboard coverage: https://the-decoder.com/open-asr-leaderboard-tests-more-than-60-speech-recognition-models-for-accuracy-and-speed/
- MarkTechPost, best open ASR models 2026: https://www.marktechpost.com/2026/07/23/best-open-speech-recognition-asr-models-in-2026-wer-languages-latency-and-license-compared/
- Nemotron 3.5 ASR: https://www.marktechpost.com/2026/06/06/nvidia-releases-nemotron-3-5-asr-a-600m-parameter-cache-aware-streaming-model-transcribing-40-language-locales-in-real-time/
- VibeVoice-ASR streaming: https://curiouslm.com/blog/vibevoice-asr-streaming-open-weights
- Qwen3-ASR: https://github.com/QwenLM/Qwen3-ASR · https://huggingface.co/Qwen/Qwen3-ASR-0.6B · https://arxiv.org/pdf/2601.21337
- Cohere Transcribe: https://huggingface.co/blog/CohereLabs/cohere-transcribe-03-2026-release · https://docs.cohere.com/docs/transcribe
- Granite Speech 4.1: https://www.marktechpost.com/2026/04/30/ibm-releases-two-granite-speech-4-1-2b-models-autoregressive-asr-with-translation-and-non-autoregressive-editing-for-fast-inference/
- Self-hosting guides: https://pinggy.io/blog/best_open_source_self_hosted_speech_to_text_models/ · https://www.thundercompute.com/blog/best-open-source-speech-to-text-models
- Aggregators (unverified): https://www.llmboard.ai/benchmarks/open-asr-overall-711 · https://benchmarklist.com/benchmarks/open_asr_leaderboard/
- Frontier: NLE https://arxiv.org/pdf/2603.08397 · MDM-ASR https://arxiv.org/pdf/2602.18952
