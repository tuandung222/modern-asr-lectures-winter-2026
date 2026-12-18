# 04 · Attention encoder-decoder (AED) & Whisper

**Code:** backends `hf`, `faster_whisper` in [`backends/engines.py`](../../src/modern_asr/backends/engines.py)

## Concepts
- **AED** (LAS, Chan 2016; Whisper, Radford 2022): encoder + autoregressive decoder with
  cross-attention. Models `p(y_u | y_<u, x)` directly → an implicit language model, punctuation
  and casing for free, but no monotonic alignment and token-by-token decoding.
- **Whisper's multitask format**: `<|startoftranscript|><|vi|><|transcribe|><|notimestamps|> text <|endoftext|>`.
  Language ID, translation and timestamps are just tokens. Prompts (`prompt_ids`) bias vocabulary.
- **30-second windows**: everything is padded to 30 s. Long-form = *sequential* decoding (slide by
  the last timestamp, the OpenAI way, best quality) or *chunked* batched decoding (fast, stitching).
- **Turbo** (large-v3-turbo): 32 encoder layers but only 4 decoder layers → ~5-8x faster with a small
  WER cost. The decoder dominates AED latency; this trade is the theme of chapters 13 and 16.
- **Failure modes**: hallucination on silence/music ("Thanks for watching!"), repetition loops,
  dropped segments. Mitigations: VAD gating, `no_speech_threshold`, `compression_ratio_threshold`,
  temperature fallback, `condition_on_previous_text=False`.
- **Distillation**: distil-whisper (2-layer decoder, pseudo-labels with WER filtering).
- Vietnamese: PhoWhisper (VinAI) fine-tunes Whisper on 844 h of VI; a strong baseline to beat.

## Lab
```bash
masr transcribe sample.wav -m whisper-large-v3-turbo -l vi
masr bench -m whisper-tiny -d librispeech-test-clean --limit 100
masr bench -m whisper-large-v3-turbo -d fleurs-vi --limit 200
masr bench -m phowhisper-large -d fleurs-vi --limit 200
```

## Exercises
1. Feed 10 s of silence to Whisper tiny with and without VAD. What comes out?
2. Compare sequential vs chunked long-form decoding on a 20 min podcast: WER and wall time.
3. Use a prompt containing rare Vietnamese names. Does recall improve? Does WER elsewhere drop?
