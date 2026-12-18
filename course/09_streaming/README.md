# 09 · Streaming ASR 🧪

**Code:** [`streaming/`](../../src/modern_asr/streaming/) ·
[`models/conformer.py`](../../src/modern_asr/models/conformer.py) (`chunk_attention_mask`) ·
**Tests:** `tests/test_streaming.py`, `tests/test_models.py`

## Latency, precisely
- **First-partial latency**: speech start → first partial on screen.
- **Finalization latency**: speech end → final text (dominated by endpointing silence + last decode).
- **Emission delay**: per word, time between the word ending in the audio and it appearing.
- **RTF** must stay < 1 under load, or the stream falls behind forever.

## Three ways to stream
1. **Re-decode + LocalAgreement** (`StreamingSession`): works with *any* offline model (Whisper,
   Qwen3-ASR...). Re-transcribe the growing buffer every `step_s`; commit words that the last n
   hypotheses agree on. Cost grows with utterance length; latency ≈ n × step.
2. **Chunked / cache-aware encoders**: train with chunk attention masks + causal conv
   (`ConformerCTC(chunk_size=…)`), infer chunk by chunk with cached keys/values and conv states.
   NeMo cache-aware FastConformer, Nemotron 3.5 ASR streaming (80 ms to 1.12 s latency chosen at
   inference), streaming Zipformer in sherpa-onnx. Compute is O(new audio).
3. **Natively streaming decoders**: transducers emit as frames arrive; delayed-streams models
   (Kyutai STT), Voxtral Realtime, Qwen3-ASR's windowed attention mode, VibeVoice-ASR-Streaming.

## Endpointing & VAD
`EnergyVAD` + `Endpointer` are the teaching version. Production: Silero VAD / TEN VAD for speech
frames, then a **turn detector** for voice agents (pauses ≠ end of turn).

## Lab
```bash
masr serve -m whisper-large-v3-turbo &
masr stream-file talk.wav -l vi            # prints partials (grey) and finals with lag
masr toy-train --chunk 4                   # streaming encoder on toy data vs full context
```

## Exercises
1. Plot finalization latency vs `endpoint_silence_s`; find where words start getting cut.
2. Sweep `step_s` ∈ {0.5, 1, 2} and `agreement_n` ∈ {1, 2, 3}: latency vs flicker vs WER.
3. Implement a real cache for `ConformerCTC` (KV cache per layer + conv state) and verify chunk-by-chunk
   outputs equal full-sequence outputs under the chunk mask.
