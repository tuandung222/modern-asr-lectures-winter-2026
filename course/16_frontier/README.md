# 16 · Frontier (as of December 2026)

Treat this as a reading list with a date on it; re-check before relying on any claim.

- **Non-autoregressive & diffusion decoding**: transcript editing instead of left-to-right decoding
  (NLE, arXiv 2603.08397), masked-diffusion decoders (MDM-ASR, arXiv 2602.18952), Granite Speech 4.1
  NAR. Goal: speech-LLM accuracy at CTC-like speed.
- **One model for streaming and offline**: Qwen3-ASR (attention window 1-8 s), Nemotron 3.5 ASR
  (latency selectable at inference), dynamic-chunk training.
- **Speaker-attributed, long-form ASR**: VibeVoice-ASR (streaming open weights, Sept 2026),
  Granite Speech 4.1 Plus, Sortformer-style diarization merged into ASR.
- **Full-duplex speech LLMs & voice agents**: ASR as one head of a model that listens while
  speaking; turn-taking prediction replaces fixed endpointing.
- **Massively multilingual**: Omnilingual ASR (1,600+ languages), zero-shot new languages from a
  few examples via in-context learning.
- **Leaderboards keep moving**: in late 2026 several new names (ensembles, 2-3B speech-LLMs) report
  ~5% average WER on the Open ASR Leaderboard; verify on the leaderboard itself.

## Exercise
Pick one paper above, reproduce its main table on a 200-utterance slice with `masr bench`, and write
up the gap between the paper and your run (normalization, data, decoding settings).
