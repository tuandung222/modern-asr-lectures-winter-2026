# Course: Modern ASR, from first principles to the 2026 state of the art

_Last updated: 2026-12-18 22:20 (GMT+7)_

Each chapter = **lecture notes → code you can read in `src/modern_asr` → a Colab notebook (pre-executed,
outputs included) → exercises**. Notebooks are built from `notebooks/py/*.py`; see
[docs/LECTURE_STYLE.md](../docs/LECTURE_STYLE.md).
Chapters marked 🧪 have code in this repo; the others are guided labs on real models.
EN and VI are both first-class: every evaluation chapter has a Vietnamese track.

| # | Chapter | You will be able to… | Code / lab | Notebook |
|---|---------|----------------------|------------|----------|
| 00 | [Setup](00_setup/README.md) | run everything with `uv`, on CPU, one H100 or a cluster | `just setup` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/00_setup.ipynb) |
| 01 | [Audio & features](01_audio_features/README.md) 🧪 | compute Whisper-exact log-mels by hand, explain every constant | `audio/features.py` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/01_audio_features.ipynb) |
| 02 | [CTC](02_ctc/README.md) 🧪 | derive and implement CTC, train a model with no alignments | `losses/ctc.py`, `masr toy-train` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/02_ctc.ipynb) |
| 03 | [Encoders](03_encoders/README.md) 🧪 | read Conformer / FastConformer / Zipformer and know why each exists | `models/conformer.py` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/03_encoders.ipynb) |
| 04 | [Attention encoder-decoder & Whisper](04_aed_whisper/README.md) | explain Whisper's tokens, long-form decoding, hallucinations | `backends hf, faster_whisper` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/04_aed_whisper.ipynb) |
| 05 | [Transducers: RNN-T & TDT](05_transducers/README.md) 🧪 | implement the RNN-T lattice, know why Parakeet is so fast | `losses/rnnt.py` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/05_transducers.ipynb) |
| 06 | [Decoding, LMs & biasing](06_decoding_lm/README.md) 🧪 | prefix beam search, shallow fusion, hotword/context biasing | `decoding/ctc.py` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/06_decoding_lm.ipynb) |
| 07 | [Self-supervised speech](07_ssl/README.md) | fine-tune wav2vec 2.0 / w2v-BERT with CTC on Vietnamese | guided | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/07_ssl.ipynb) |
| 08 | [Speech-LLMs](08_speech_llm/README.md) | understand Qwen3-ASR, Granite Speech, Voxtral; when they win/lose | `backends remote` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/08_speech_llm.ipynb) |
| 09 | [Streaming](09_streaming/README.md) 🧪 | chunked/cache-aware streaming vs. LocalAgreement; measure latency | `streaming/` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/09_streaming.ipynb) |
| 10 | [Long-form, timestamps, diarization](10_long_form/README.md) | VAD segmentation, forced alignment, who-spoke-when | guided | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/10_long_form.ipynb) |
| 11 | [Evaluation](11_evaluation/README.md) 🧪 | WER/CER/RTFx done right, VI normalization, leaderboard protocol | `metrics/`, `masr bench` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/11_evaluation.ipynb) |
| 12 | [Fine-tuning (Vietnamese)](12_finetuning_vi/README.md) | adapt Whisper / Parakeet / Qwen3-ASR to Vietnamese, avoid the traps | guided | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/12_finetuning_vi.ipynb) |
| 13 | [Quantization & efficiency](13_quantization/README.md) | int8/int4/FP8, ONNX, CTranslate2, GGUF; measure the WER cost | `masr bench` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/13_quantization.ipynb) |
| 14 | [Serving: offline & online](14_serving/README.md) 🧪 | batch pipelines, OpenAI-compatible API, WebSocket streaming, vLLM | `serve/`, `masr serve` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/14_serving.ipynb) |
| 15 | [Edge & on-device](15_edge/README.md) | sherpa-onnx, whisper.cpp, Moonshine, MLX/CoreML | `backends sherpa` | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/15_edge.ipynb) |
| 16 | [Frontier (late 2026)](16_frontier/README.md) | NAR/diffusion decoding, unified streaming, full-duplex speech | reading list | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/16_frontier.ipynb) |

**Suggested paths**
- *"I want to understand it"*: 01 → 02 → 03 → 05 → 06 → 09 → 11.
- *"I need a Vietnamese ASR service next week"*: 11 → 04 → 08 → 12 → 13 → 14.
- *"I care about latency / voice agents"*: 09 → 05 → 14 → 15 → 16.

Model landscape and sources: [docs/landscape-2026.md](../docs/landscape-2026.md).
Vietnamese specifics (datasets, normalization, models): [docs/vietnamese.md](../docs/vietnamese.md).
