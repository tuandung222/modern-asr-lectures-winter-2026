<div align="center">

# Modern ASR · Lectures, Winter 2026

**Learn modern speech recognition by building it, measuring it, and shipping it.**

From a log-mel spectrogram and a CTC loss written by hand, to 2026 speech-LLMs, streaming,
quantization and an OpenAI-compatible server. 17 lectures, 17 runnable Colab notebooks,
one small tested library. English + Vietnamese.

[![CI](https://github.com/tuandung222/modern-asr-lectures-winter-2026/actions/workflows/ci.yml/badge.svg)](https://github.com/tuandung222/modern-asr-lectures-winter-2026/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/00_setup.ipynb)

[Lectures](#the-lectures) · [Quick start](#quick-start) · [What you build](#what-you-build) ·
[Tiếng Việt](README.vi.md)

</div>

---

## Why this course

Most ASR material is either a paper you can't run or a library call you can't see inside.
This course does both halves, side by side:

- **Understand.** Implement the core ideas yourself (features, CTC, RNN-T, Conformer, beam search,
  WER) and check them numerically against PyTorch and 🤗 Transformers. Every from-scratch piece has
  a test that proves it matches the reference.
- **Use.** Run current models (Whisper, PhoWhisper, Parakeet, Qwen3-ASR, Granite Speech,
  sherpa-onnx…) behind *one* interface, so comparing them is a one-line change.
- **Ship.** Benchmark accuracy *and* speed, stream with low latency, quantize, and serve through an
  OpenAI-compatible API.

Vietnamese is a first-class citizen, not an afterthought: tone-aware text normalization,
Vietnamese benchmarks, and a fine-tuning lecture built around Vietnamese data.

**Who it's for:** ML engineers and students who know Python and basic PyTorch and want to work on
speech. No prior signal-processing or ASR background is assumed.

## The lectures

Every lecture has written notes and a pre-executed notebook you can open in Colab.
🧪 = the lecture's core algorithm is implemented from scratch in this repo.
Notebooks marked **GPU** fit a free Colab T4; all others run on a CPU.

| # | Lecture | Level | Time | Notebook |
|:-:|---|---|:-:|:-:|
| 00 | [Setup: environment, repo tour, a first transcription](course/00_setup/README.md) | beginner | 1.5 h | [Open][nb00] |
| 01 | [Audio & acoustic features](course/01_audio_features/README.md) 🧪 | beginner | 3 h | [Open][nb01] |
| 02 | [Connectionist Temporal Classification (CTC)](course/02_ctc/README.md) 🧪 | intermediate | 3.5 h | [Open][nb02] |
| 03 | [Encoders: Transformer → Conformer → FastConformer / Zipformer](course/03_encoders/README.md) 🧪 | intermediate | 3 h | [Open][nb03] |
| 04 | [Attention encoder-decoders & Whisper](course/04_aed_whisper/README.md) | intermediate | 3 h | [Open][nb04] **GPU** |
| 05 | [Transducers: RNN-T, pruned RNN-T, TDT](course/05_transducers/README.md) 🧪 | intermediate → advanced | 3.5 h | [Open][nb05] |
| 06 | [Decoding, language models & contextual biasing](course/06_decoding_lm/README.md) 🧪 | intermediate | 3 h | [Open][nb06] |
| 07 | [Self-supervised speech representations](course/07_ssl/README.md) | intermediate | 3 h | [Open][nb07] **GPU** |
| 08 | [Speech-LLMs: encoder + adapter + LLM](course/08_speech_llm/README.md) | intermediate | 3 h | [Open][nb08] **GPU** |
| 09 | [Streaming ASR](course/09_streaming/README.md) 🧪 | intermediate | 3 h | [Open][nb09] |
| 10 | [Long-form audio, timestamps, forced alignment, diarization](course/10_long_form/README.md) | intermediate | 3 h | [Open][nb10] **GPU** |
| 11 | [Evaluation done right](course/11_evaluation/README.md) 🧪 | intermediate | 2.5 h | [Open][nb11] |
| 12 | [Fine-tuning for Vietnamese](course/12_finetuning_vi/README.md) | advanced | 3 h | [Open][nb12] **GPU** |
| 13 | [Quantization & efficiency](course/13_quantization/README.md) | intermediate | 2.5 h | [Open][nb13] **GPU** |
| 14 | [Serving: offline batch & online streaming](course/14_serving/README.md) 🧪 | intermediate | 2.5 h | [Open][nb14] |
| 15 | [Edge & on-device ASR](course/15_edge/README.md) | intermediate | 3 h | [Open][nb15] |
| 16 | [Frontier: where ASR is going (December 2026)](course/16_frontier/README.md) | advanced | 3 h | [Open][nb16] |

**Three ways through it**

| If you want to… | Follow |
|---|---|
| understand how ASR works, bottom-up | 01 → 02 → 03 → 05 → 06 → 09 → 11 |
| ship a Vietnamese ASR service soon | 11 → 04 → 08 → 12 → 13 → 14 |
| build low-latency / voice-agent ASR | 09 → 05 → 14 → 15 → 16 |

Full syllabus with what each lecture teaches: [course/README.md](course/README.md).

## Quick start

**In the browser (no install).** Click any *Open* link above. The first cell installs this repo
into the Colab runtime; GPU notebooks ask for a T4 runtime.

**Locally** (needs [uv](https://docs.astral.sh/uv/) and `ffmpeg`):

```bash
git clone https://github.com/tuandung222/modern-asr-lectures-winter-2026.git
cd modern-asr-lectures-winter-2026
uv sync --group dev --extra serve      # core + server; add --extra hf for 🤗 models and datasets
uv run pytest -m "not slow"            # fast test suite, under a minute on a laptop CPU
```

Then try the command-line tool:

```bash
uv run masr toy-train --steps 400                                       # train a Conformer-CTC on CPU (~1 min)
uv run masr bench -m whisper-tiny -d librispeech-test-clean --limit 100  # WER, CER, speed (RTFx)
uv run masr serve -m whisper-large-v3-turbo                             # OpenAI-compatible REST + WebSocket
uv run masr stream-file talk.wav -l vi                                  # watch partial and final results arrive
```

## What you build

```mermaid
flowchart LR
    A[audio] --> F[features<br/>log-mel, SpecAugment]
    F --> E[encoder<br/>Conformer, chunked]
    E --> L[CTC / RNN-T<br/>losses]
    E --> D[decoding<br/>greedy, beam + LM]
    D --> T[text]
    subgraph engines[one Transcriber interface]
      W[Whisper / PhoWhisper] --- N[Parakeet / Canary]
      N --- Q[Qwen3-ASR via vLLM]
      Q --- S[sherpa-onnx]
    end
    T -.-> B[bench<br/>WER / CER / RTFx]
    engines --> B
    engines --> ST[streaming<br/>VAD + LocalAgreement]
    ST --> SV[server<br/>REST + WebSocket]
```

| Path | What's there |
|---|---|
| [`course/`](course/README.md) | the 17 lectures |
| [`notebooks/`](notebooks/) | one Colab notebook per lecture, with outputs (sources in `notebooks/py/`) |
| [`src/modern_asr/audio`](src/modern_asr/audio) | resampling, STFT, mel filterbank, Whisper-exact log-mel, SpecAugment |
| [`src/modern_asr/losses`](src/modern_asr/losses) | CTC and RNN-T losses, checked against PyTorch and brute force |
| [`src/modern_asr/decoding`](src/modern_asr/decoding) | greedy and prefix beam search with LM shallow fusion |
| [`src/modern_asr/models`](src/modern_asr/models) | a readable Conformer-CTC with chunked (streaming) attention |
| [`src/modern_asr/backends`](src/modern_asr/backends) | `Transcriber` adapters: 🤗 Transformers, faster-whisper, NeMo, sherpa-onnx, any OpenAI-compatible server |
| [`src/modern_asr/streaming`](src/modern_asr/streaming) | VAD, endpointing, LocalAgreement, a streaming session that works with any model |
| [`src/modern_asr/serve`](src/modern_asr/serve) | FastAPI: `POST /v1/audio/transcriptions` and a `/v1/stream` WebSocket |
| [`src/modern_asr/bench`](src/modern_asr/bench) | WER / CER / RTFx on Hub datasets, streamed instead of downloaded |
| [`src/modern_asr/text`](src/modern_asr/text) | English and Vietnamese normalization (Unicode NFC, tone placement `hòa` / `hoà`) |
| [`docs/landscape-2026.md`](docs/landscape-2026.md) | who's who of open ASR models in late 2026, with sources |
| [`docs/vietnamese.md`](docs/vietnamese.md) | Vietnamese data, pitfalls and a benchmark checklist |

## How the repo is built

- **Tooling:** [uv](https://docs.astral.sh/uv/) for environments, [ruff](https://docs.astral.sh/ruff/)
  for lint and format, [ty](https://docs.astral.sh/ty/) for type checks (advisory), pytest,
  [just](https://just.systems/) as a task runner, pre-commit with gitleaks so tokens never reach git.
- **Tested claims:** each from-scratch algorithm has a parity test against a reference
  implementation; CI also checks that notebooks match their sources and that executed outputs
  contain no machine-specific paths.
- **One interface, many engines:** benchmarking, streaming and serving code never changes when a new
  model ships. Add a YAML entry in [`configs/models.yaml`](src/modern_asr/configs/models.yaml), or a
  ~30-line adapter.
- **Honest registry:** a model is marked `verified: true` only after this repo has benchmarked it.
- **Agent-friendly:** [`AGENTS.md`](AGENTS.md) and [`.claude/skills/`](.claude/skills) tell coding
  agents how to add a model or run a benchmark safely.

## Contributing

Corrections, new lectures and new model adapters are welcome. Please read
[`AGENTS.md`](AGENTS.md) (commands and conventions) and
[`docs/LECTURE_STYLE.md`](docs/LECTURE_STYLE.md) (lecture and notebook format), run
`uv run pytest -m "not slow"` and `uv run ruff check .`, then open a pull request.

## Citation

```bibtex
@misc{modern_asr_lectures_2026,
  author       = {tuandung222},
  title        = {Modern ASR: Lectures, Winter 2026},
  year         = {2026},
  howpublished = {\url{https://github.com/tuandung222/modern-asr-lectures-winter-2026}}
}
```

## License

Code and text are released under [Apache-2.0](LICENSE). Models and datasets used in the lectures
keep their own licenses; check each model or dataset card before commercial use.

[nb00]: https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/00_setup.ipynb
[nb01]: https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/01_audio_features.ipynb
[nb02]: https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/02_ctc.ipynb
[nb03]: https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/03_encoders.ipynb
[nb04]: https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/04_aed_whisper.ipynb
[nb05]: https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/05_transducers.ipynb
[nb06]: https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/06_decoding_lm.ipynb
[nb07]: https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/07_ssl.ipynb
[nb08]: https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/08_speech_llm.ipynb
[nb09]: https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/09_streaming.ipynb
[nb10]: https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/10_long_form.ipynb
[nb11]: https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/11_evaluation.ipynb
[nb12]: https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/12_finetuning_vi.ipynb
[nb13]: https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/13_quantization.ipynb
[nb14]: https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/14_serving.ipynb
[nb15]: https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/15_edge.ipynb
[nb16]: https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/16_frontier.ipynb
