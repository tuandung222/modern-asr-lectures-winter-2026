# Course: Modern ASR, from first principles to the 2026 state of the art

_Last updated: 2026-12-18 22:20 (GMT+7)_

Each chapter = **concepts → code you can read in `src/modern_asr` → a lab you can run → exercises**.
Chapters marked 🧪 have code in this repo; the others are guided labs on real models.
EN and VI are both first-class: every evaluation chapter has a Vietnamese track.

| # | Chapter | You will be able to… | Code / lab |
|---|---------|----------------------|------------|
| 00 | [Setup](00_setup/README.md) | run everything with `uv`, on CPU, one H100 or a cluster | `just setup` |
| 01 | [Audio & features](01_audio_features/README.md) 🧪 | compute Whisper-exact log-mels by hand, explain every constant | `audio/features.py` |
| 02 | [CTC](02_ctc/README.md) 🧪 | derive and implement CTC, train a model with no alignments | `losses/ctc.py`, `masr toy-train` |
| 03 | [Encoders](03_encoders/README.md) 🧪 | read Conformer / FastConformer / Zipformer and know why each exists | `models/conformer.py` |
| 04 | [Attention encoder-decoder & Whisper](04_aed_whisper/README.md) | explain Whisper's tokens, long-form decoding, hallucinations | `backends hf, faster_whisper` |
| 05 | [Transducers: RNN-T & TDT](05_transducers/README.md) 🧪 | implement the RNN-T lattice, know why Parakeet is so fast | `losses/rnnt.py` |
| 06 | [Decoding, LMs & biasing](06_decoding_lm/README.md) 🧪 | prefix beam search, shallow fusion, hotword/context biasing | `decoding/ctc.py` |
| 07 | [Self-supervised speech](07_ssl/README.md) | fine-tune wav2vec 2.0 / w2v-BERT with CTC on Vietnamese | guided |
| 08 | [Speech-LLMs](08_speech_llm/README.md) | understand Qwen3-ASR, Granite Speech, Voxtral; when they win/lose | `backends remote` |
| 09 | [Streaming](09_streaming/README.md) 🧪 | chunked/cache-aware streaming vs. LocalAgreement; measure latency | `streaming/` |
| 10 | [Long-form, timestamps, diarization](10_long_form/README.md) | VAD segmentation, forced alignment, who-spoke-when | guided |
| 11 | [Evaluation](11_evaluation/README.md) 🧪 | WER/CER/RTFx done right, VI normalization, leaderboard protocol | `metrics/`, `masr bench` |
| 12 | [Fine-tuning (Vietnamese)](12_finetuning_vi/README.md) | adapt Whisper / Parakeet / Qwen3-ASR to Vietnamese, avoid the traps | guided |
| 13 | [Quantization & efficiency](13_quantization/README.md) | int8/int4/FP8, ONNX, CTranslate2, GGUF; measure the WER cost | `masr bench` |
| 14 | [Serving: offline & online](14_serving/README.md) 🧪 | batch pipelines, OpenAI-compatible API, WebSocket streaming, vLLM | `serve/`, `masr serve` |
| 15 | [Edge & on-device](15_edge/README.md) | sherpa-onnx, whisper.cpp, Moonshine, MLX/CoreML | `backends sherpa` |
| 16 | [Frontier (late 2026)](16_frontier/README.md) | NAR/diffusion decoding, unified streaming, full-duplex speech | reading list |

**Suggested paths**
- *"I want to understand it"*: 01 → 02 → 03 → 05 → 06 → 09 → 11.
- *"I need a Vietnamese ASR service next week"*: 11 → 04 → 08 → 12 → 13 → 14.
- *"I care about latency / voice agents"*: 09 → 05 → 14 → 15 → 16.

Model landscape and sources: [docs/landscape-2026.md](../docs/landscape-2026.md).
Vietnamese specifics (datasets, normalization, models): [docs/vietnamese.md](../docs/vietnamese.md).
