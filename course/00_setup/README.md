# Lecture 00 · Setup: environment, repo tour and a first transcription

> **Level** beginner · **Time** ~1.5 h (reading + lab) ·
> **Prerequisites** Python, basic PyTorch · **Runtime** CPU · _Last updated: 2026-12-18 23:16 (GMT+7)_

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/00_setup.ipynb)

## Learning objectives
- **Set up** a working environment three ways (Colab, a laptop with `uv`, a shared GPU server) and
  install only the extras a chapter needs.
- **Navigate** the repository: tell the from-scratch teaching code apart from the integration code.
- **Explain** the `Transcriber` contract (16 kHz mono float32 in, `Transcript` out) and how a
  registry key such as `whisper-tiny` becomes a running model.
- **Transcribe** English and Vietnamese audio streamed from the Hugging Face Hub with one line of code.
- **Compute** a word error rate that means something, by normalizing both sides first.

## 1. Motivation

Speech recognition in 2026 is a zoo: attention encoder-decoders (Whisper), transducers (Parakeet),
CTC models, speech-LLMs (Qwen3-ASR, Granite Speech), each shipped by a different toolkit
(`transformers`, NeMo, CTranslate2, sherpa-onnx, vLLM). If every lecture used a different API, you
would spend the course fighting installs instead of learning ASR.

This repository makes two promises that the rest of the course relies on:

1. **Everything you are taught from first principles is code you can read and run on a CPU**
   (features, CTC, RNN-T, beam search, a Conformer), tested against a reference implementation.
2. **Every real model hides behind one interface**, so benchmarking, streaming and serving code is
   written once and never changes when a new model appears.

This lecture gets your environment working and walks through that interface end to end: from a
registry key to a transcript to a WER number.

## 2. Three ways to run the course

```mermaid
flowchart LR
    A[Colab<br/>zero install, free T4] --> D[notebooks/NN_slug.ipynb]
    B[Laptop<br/>uv + CPU] --> D
    B --> E[masr CLI + pytest]
    C[Shared GPU server<br/>uv + CUDA] --> D
    C --> E
```

### 2.1 Colab (fastest start)
Click the badge at the top of a lecture. The first code cell of every notebook installs the course
package from GitHub **only if it is missing**, with just the extras that notebook needs:

```python
if importlib.util.find_spec("modern_asr") is None:  # Colab: install the course package (+ extras)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "modern-asr[hf] @ git+https://github.com/tuandung222/modern-asr-lectures-winter-2026",
        ],
        check=True,
    )
```

Colab already ships PyTorch; the notebooks never reinstall or pin it. For GPU lectures, choose
*Runtime → Change runtime type → T4 GPU*. Lectures 00-02 run on CPU.

### 2.2 A laptop with `uv`
The project uses [uv](https://docs.astral.sh/uv/) for environments and lockfiles and
[just](https://github.com/casey/just) as an optional task runner (every recipe is a plain command):

```bash
uv tool install rust-just          # task runner (optional)
just setup                         # = uv sync --group dev --extra serve
just test                          # fast CPU tests: uv run pytest -m "not slow"
uv sync --extra hf --extra serve   # add Hugging Face models + streaming datasets
uv run masr --help
```

The package needs Python ≥ 3.11 (`requires-python = ">=3.11,<3.14"` in `pyproject.toml`). The core
install is small: numpy, scipy, soundfile, torch, pyyaml, typer, rich, httpx. Everything heavy is an
**extra**; install only what a chapter needs:

| Extra | Pulls in | Needed for |
|---|---|---|
| `hf` | `transformers`, `accelerate`, `datasets` | Whisper / PhoWhisper / Moonshine, streamed eval sets (00, 01, 04, 11, 12…) |
| `faster-whisper` | `faster-whisper` (CTranslate2) | int8 Whisper (13) |
| `nemo` | `nemo_toolkit[asr]` | Parakeet, Canary, cache-aware streaming (05, 09); several GB, install last |
| `sherpa` | `sherpa-onnx` | Zipformer / Paraformer on CPU and edge (15) |
| `serve` | `fastapi`, `uvicorn`, `websockets`… | the OpenAI-compatible server (14) |
| `all` | `hf`, `faster-whisper`, `sherpa`, `serve` | everything except NeMo |

**Reusing an existing PyTorch environment** saves gigabytes on machines that already have CUDA
PyTorch: `uv venv --system-site-packages --python <env>/bin/python`, then `uv pip install` only the
light dependencies.

### 2.3 Hardware tiers
- **CPU laptop**: chapters 01-03, 05, 06, 09 (toy), 11, 15 run fully.
- **One GPU (≥ 16 GB)**: every inference/benchmark lab; LoRA fine-tuning of ≤ 2B models.
- **Multi-GPU / cluster**: full fine-tuning, large-scale benchmarking, vLLM serving of speech-LLMs.

### 2.4 Shared-server etiquette
Most of us share GPU machines. The rules in [`AGENTS.md`](../../AGENTS.md) apply to humans too:

| Do | Why |
|---|---|
| `nvidia-smi`, then `export CUDA_VISIBLE_DEVICES=<free id>` | don't land on a colleague's GPU |
| `export OMP_NUM_THREADS=8` (the notebooks call `torch.set_num_threads(min(8, os.cpu_count()))`) | PyTorch grabs every core by default and stalls everyone |
| `export HF_HOME=/big/volume/hf UV_CACHE_DIR=/big/volume/uv` | model weights and wheels fill a small home disk fast |
| stream datasets (`streaming=True`), use `--limit` | no 100 GB downloads for a 20-utterance smoke test |
| run long jobs in `tmux` or a job runner | a closed laptop lid must not kill training |
| never commit audio, weights, `runs/` or tokens | `.gitignore` + the gitleaks pre-commit hook enforce most of it |

Gated models need a Hugging Face token. Put it in the environment (`HF_TOKEN`) or, on Colab, in
*Secrets* (`google.colab.userdata`); never in code, YAML, notebooks or command lines.

## 3. A tour of the repository

```
modern-asr-lectures-winter-2026/
├── course/NN_slug/README.md     ← the lectures (this file)
├── notebooks/py/NN_slug.py      ← notebook sources (jupytext "percent" format)
├── notebooks/NN_slug.ipynb      ← built by scripts/build_notebooks.py, opened by Colab
├── src/modern_asr/
│   ├── audio/      features.py (STFT, mel, log-mel, SpecAugment), io.py (load, resample)   ← L01
│   ├── losses/     ctc.py, rnnt.py (from scratch, checked against PyTorch / brute force)   ← L02, L05
│   ├── decoding/   ctc.py (greedy, prefix beam search + LM fusion)                        ← L02, L06
│   ├── models/     conformer.py (Conformer-CTC with chunked attention)                    ← L03, L09
│   ├── data/       toy.py (ToneSpeech: synthetic "speech" for CPU training)               ← L02
│   ├── labs/       toy_ctc.py (the `masr toy-train` lab)                                  ← L02
│   ├── metrics/    wer.py (Levenshtein with S/D/I backtrace)                              ← L00, L11
│   ├── text/       normalize.py (EN + VI normalization)                                   ← L00, L11
│   ├── backends/   base.py (Transcriber), engines.py (hf, faster_whisper, nemo, sherpa, remote)
│   ├── streaming/  VAD, endpointing, LocalAgreement, streaming session                    ← L09
│   ├── serve/      FastAPI: /v1/audio/transcriptions + /v1/stream WebSocket               ← L14
│   ├── bench/      runner.py (WER / CER / RTFx on streamed Hub datasets)                  ← L11
│   ├── configs/    models.yaml, datasets.yaml (registries)
│   └── cli.py      the `masr` command
├── tests/          one test per algorithm, against its library twin
└── docs/           landscape-2026.md, vietnamese.md, LECTURE_STYLE.md
```

Two kinds of code live side by side ([`AGENTS.md`](../../AGENTS.md)):

- **From-scratch teaching code** (`audio/features.py`, `losses/`, `decoding/`, `models/`,
  `metrics/`): readable first, loops over time are fine, and every algorithm has a test that checks
  numerical parity with a reference (`torch.stft`, `torch.nn.functional.ctc_loss`,
  `WhisperFeatureExtractor`, brute-force enumeration…).
- **Integration code** (`backends/`, `streaming/`, `serve/`, `bench/`): thin adapters around real
  engines, kept small so you can read them in one sitting.

Run the fast test suite once after installing; it needs no network and no GPU:

```bash
uv run pytest -m "not slow"     # < 1 min on CPU
uv run pytest                   # + slow tests: tiny training, transformers parity (needs [hf])
```

## 4. One interface for every engine

### 4.1 The contract
Every model in this course is a `Transcriber`: it takes **16 kHz, mono, float32 samples in [-1, 1]**
and returns a `Transcript`.

```mermaid
flowchart LR
    F["file / bytes / Hub row"] -->|load_audio| W["np.float32, 16 kHz mono"]
    W -->|"backend.transcribe(audio, language=...)"| T["Transcript(text, segments, rtfx)"]
    T -->|"normalize(text, lang)"| N[normalized text]
    R[reference] -->|"normalize(ref, lang)"| N2[normalized ref]
    N --> M["wer / cer"]
    N2 --> M
```

#### Code walkthrough: `Transcriber` and `BaseTranscriber`
`src/modern_asr/backends/base.py`:

```python
@runtime_checkable
class Transcriber(Protocol):
    name: str
    sample_rate: int

    def transcribe(self, audio: np.ndarray, *, language: str | None = None) -> Transcript: ...


class BaseTranscriber:
    """Convenience base: subclasses implement ``_run`` and get timing for free."""

    name = "base"
    sample_rate = 16_000

    def __init__(self, model_id: str = "", **options: Any) -> None:
        self.model_id = model_id
        self.options = options

    def _run(self, audio: np.ndarray, language: str | None) -> Transcript:
        raise NotImplementedError

    def transcribe(self, audio: np.ndarray, *, language: str | None = None) -> Transcript:
        audio = np.ascontiguousarray(audio, dtype=np.float32)
        t0 = time.perf_counter()
        out = self._run(audio, language)
        out.compute_seconds = time.perf_counter() - t0
        out.audio_seconds = audio.size / self.sample_rate
        return out
```

- `Transcriber` is a `typing.Protocol`: anything with `name`, `sample_rate` and a matching
  `transcribe` method qualifies, no inheritance required. `@runtime_checkable` lets you
  `isinstance(obj, Transcriber)`.
- `BaseTranscriber.transcribe` does the bookkeeping every engine needs: it forces contiguous
  float32, times the call and records how much audio was processed. Engines only write `_run`.
- From those two numbers `Transcript.rtfx` is derived: **RTFx = audio seconds / compute seconds**,
  the inverse real-time factor. RTFx 30 means one hour of audio takes two minutes. Higher is faster.

```python
@dataclass
class Transcript:
    text: str
    segments: list[Segment] = field(default_factory=list)
    language: str | None = None
    audio_seconds: float = 0.0
    compute_seconds: float = 0.0
```

### 4.2 From a registry key to a model
Models and datasets are described in YAML files shipped inside the package
(`src/modern_asr/configs/models.yaml`, `datasets.yaml`). An entry looks like this:

```yaml
whisper-tiny:
  backend: hf
  model_id: openai/whisper-tiny
  family: AED (Whisper)
  params: 39M
  languages: 99 (incl. vi)
  license: MIT
  released: 2022-09
  notes: "smoke tests and CPU labs. Bench 2026-12-18 (CPU, batch 1, 20 utts librispeech-test-clean): WER 8.4%, RTFx 11.5"
  verified: true
```

`verified: true` is set **only after this repo's benchmark actually ran the model**. Every other
entry came from a model card and may need its id or options fixed. Treat it as a claim, not a fact.

#### Code walkthrough: `resolve_model` and `load_backend`
`src/modern_asr/registry.py`:

```python
def resolve_model(ref: str) -> ModelSpec:
    reg = models()
    if ref in reg:
        return reg[ref]
    backend, sep, model_id = ref.partition(":")
    if sep and backend in ENGINES:
        return ModelSpec(key=ref, backend=backend, model_id=model_id)
    raise KeyError(
        f"unknown model '{ref}'. Use a key from `masr models` or '<backend>:<model_id>' "
        f"with backend in {sorted(ENGINES)}"
    )


def load_backend(ref: str, **overrides: Any) -> Transcriber:
    spec = resolve_model(ref)
    engine = ENGINES[spec.backend]
    return engine(spec.model_id, **{**spec.options, **overrides})
```

- A reference is either a registry key (`"whisper-tiny"`) or an ad-hoc `"<backend>:<model_id>"`
  (`"hf:openai/whisper-base"`), so you can try any Hub model without editing YAML.
- `resolve_model` never downloads anything; `load_backend` instantiates the engine class, which is
  where weights are fetched. Keyword `overrides` beat the YAML `options` (e.g. `device="cpu"`).
- `ENGINES` maps backend names (`dummy`, `hf`, `faster_whisper`, `nemo`, `sherpa`, `remote`) to
  classes in `backends/engines.py`. Each class imports its heavy library inside `__init__`, so
  `import modern_asr` stays light and you only need the extras you use.

#### Code walkthrough: the `hf` engine
`src/modern_asr/backends/engines.py` wraps a `transformers` ASR pipeline:

```python
        device = pick_device(options.pop("device", None))
        dtype = torch.float16 if device == "cuda" else torch.float32
        kwargs: dict[str, Any] = {"model": model_id, "device": device, "dtype": dtype}
        if options.get("trust_remote_code"):
            kwargs["trust_remote_code"] = True
        if options.get("chunk_length_s"):
            kwargs["chunk_length_s"] = options["chunk_length_s"]
        self.pipe = pipeline("automatic-speech-recognition", **kwargs)
        self.is_whisper = "whisper" in self.pipe.model.config.model_type

    def _run(self, audio: np.ndarray, language: str | None) -> Transcript:
        call: dict[str, Any] = {}
        if self.is_whisper:
            gen: dict[str, Any] = {"task": "transcribe"}
            if language:
                gen["language"] = language
            call["generate_kwargs"] = gen
            call["return_timestamps"] = self.options.get(
                "return_timestamps", audio.size > 30 * 16_000
            )
        out = self.pipe({"raw": audio, "sampling_rate": self.sample_rate}, **call)
```

- Device is picked automatically (`cuda` → `mps` → `cpu`, see `pick_device`); fp16 on CUDA, fp32
  elsewhere.
- For Whisper, the language is passed explicitly. Without it Whisper detects the language itself
  and, on short or noisy clips, sometimes picks the wrong one.
- Whisper reads 30 s windows (Lecture 04). For longer input the engine turns on
  `return_timestamps`, which makes `transformers` use Whisper's sequential long-form decoding.
  Several LibriSpeech test-clean utterances in the lab are just over 30 s, so this path is exercised.

### 4.3 Getting audio: streamed datasets
`iter_dataset` in `src/modern_asr/bench/runner.py` reads a registered dataset lazily and decodes the
audio itself:

```python
    ds = datasets.load_dataset(
        spec.path,
        spec.config,
        data_dir=spec.data_dir,
        split=spec.split,
        streaming=True,
        revision=spec.revision,
    )
    ds = ds.cast_column(spec.audio, datasets.Audio(decode=False))
    for i, row in enumerate(ds):
        if limit is not None and i >= limit:
            break
        audio = row[spec.audio]
        src = audio.get("bytes") or audio.get("path")
        yield Utterance(id=str(row.get("id", i)), audio=load_audio(src), text=row[spec.text])
```

- `streaming=True`: rows arrive over HTTP; nothing but cache metadata is written to disk.
- `Audio(decode=False)` hands us the raw encoded bytes (FLAC, WAV…), which `load_audio` decodes
  with soundfile (falling back to ffmpeg) and resamples to 16 kHz mono. This avoids an extra audio
  decoding dependency in `datasets` and guarantees the `Transcriber` contract.
- Registered sets: `librispeech-test-clean`, `librispeech-test-other`, `earnings22` (all from
  `hf-audio/esb-datasets-test-only-sorted`, the Open ASR Leaderboard's evaluation mirror) and
  `fleurs-vi` (`google/fleurs`, read from its auto-converted Parquet branch so no dataset script
  has to run).

## 5. A WER that means something

Word error rate is the edit distance between reference and hypothesis word sequences, divided by
the number of reference words:

$$\mathrm{WER} = \frac{S + D + I}{N}$$

with $S$ substitutions, $D$ deletions, $I$ insertions and $N$ reference words. It can exceed 100 %
(many insertions). Corpus WER sums errors over all utterances before dividing; it is not the mean of
per-utterance WERs. Lecture 11 covers evaluation in depth; here we need one rule:

> **Normalize both sides the same way before scoring.**

LibriSpeech references are lower-cased words without punctuation in this mirror; Whisper writes
"Yesterday, you were trembling…". Without normalization, every capital letter and comma is an error.

#### Code walkthrough: `normalize`
`src/modern_asr/text/normalize.py`:

```python
def normalize_en(text: str) -> str:
    return _basic(text, "NFKC")


def normalize_vi(text: str, tone_style: Literal["old", "new"] = "old") -> str:
    # NFC (not NFKC) keeps Vietnamese letters intact; then unify tone placement.
    return normalize_vi_tone_placement(_basic(text, "NFC"), tone_style)


def normalize(text: str, lang: str | None = "en") -> str:
    if lang and lang.lower().startswith("vi"):
        return normalize_vi(text)
    return normalize_en(text)
```

`_basic` lower-cases, unifies apostrophes, replaces punctuation with spaces and collapses
whitespace. It does **not** spell out numbers ("5" vs "five"); that is a deliberate,
dataset-dependent decision discussed in Lecture 11.

Scoring is then one call to `wer` (defined in `src/modern_asr/metrics/wer.py`):

```python
from modern_asr.metrics import wer
from modern_asr.text import normalize

wer(refs, hyps, normalizer=lambda s: normalize(s, "en"))
```

## 6. Lab

Notebook: [`notebooks/00_setup.ipynb`](../../notebooks/00_setup.ipynb) (source
[`notebooks/py/00_setup.py`](../../notebooks/py/00_setup.py)). CPU, a few minutes; downloads
whisper-tiny (~150 MB) and streams a few MB of audio.

1. **Environment check**: Python, package versions, device, CPU threads, `HF_HOME`.
2. **Registry tour**: print `models()` and `datasets()`; resolve `whisper-tiny`,
   `hf:openai/whisper-base`, `faster_whisper:large-v3-turbo` without downloading; see the error for
   an unknown key.
3. **The contract without a model**: `load_backend("dummy")` returns a `Transcript` for one second
   of silence.
4. **Load whisper-tiny** and feed it one second of a pure 440 Hz tone. In our run it answered
   *"Thank you very much."*: a hallucination on non-speech input, a failure mode you will meet
   again in Lectures 04 and 10.
5. **Three LibriSpeech test-clean utterances**: transcribe with `language="en"`, print reference,
   hypothesis and RTFx.
6. **Score them** with and without normalization. In our run (CPU, transformers 5.x) the same
   hypotheses scored 29.8 % WER raw and 10.6 % normalized. Three utterances is a smoke test; the
   repo's 20-utterance run gave 8.4 % (`models.yaml`).
7. **Three FLEURS vi_vn utterances** with `language="vi"`, scored with `normalize(.., "vi")`. Our
   run: 60.9 % WER, 30.4 % CER on three utterances; the repo's 20-utterance run gave 72 % WER.
   whisper-tiny is not a Vietnamese model.
8. **Optional audio player** (Colab/Jupyter only) and the equivalent CLI commands.

Equivalent CLI:

```bash
uv run masr models                                             # the registry as a table
uv run masr datasets
uv run masr transcribe speech.wav -m whisper-tiny -l en        # any format ffmpeg reads
uv run masr transcribe speech.wav -m hf:openai/whisper-base --json
uv run masr bench -m whisper-tiny -d librispeech-test-clean --limit 20
uv run masr bench -m whisper-tiny -d fleurs-vi --limit 20
```

`masr bench` writes one JSON line per utterance to `runs/<model>__<dataset>.jsonl`, plus a summary
line with WER, CER and RTFx, so runs are diffable.

## 7. Common pitfalls
- **Wrong sample rate.** Feeding 44.1 kHz or 8 kHz audio as if it were 16 kHz produces fluent
  nonsense, not an error. Always go through `load_audio` (or `resample`) and check
  `audio.size / 16000` against the real duration.
- **Integer PCM not scaled.** int16 samples are in [-32768, 32767]; models expect floats in [-1, 1].
  `pcm16_to_float` divides by 32768. A max absolute value far above 1 is the tell-tale sign.
- **Stereo.** `load_audio` averages channels. If you load audio yourself, check `audio.ndim == 1`.
- **Comparing un-normalized WERs.** Always state the normalizer. A "WER improvement" that comes from
  punctuation is not an improvement.
- **Trusting three utterances.** Small samples swing by tens of points. Use `--limit 100` or more
  before drawing conclusions.
- **Filling the home disk.** Set `HF_HOME` and `UV_CACHE_DIR` to a large volume before the first
  download, not after the disk is full.
- **Taking someone else's GPU.** `nvidia-smi` first, then `CUDA_VISIBLE_DEVICES`. GPU 0 is the one
  everyone lands on by default.
- **Reinstalling torch on Colab.** `pip install torch==…` in a notebook can break Colab's CUDA build.
  The setup cell never touches torch.
- **Old `transformers` on a reused environment.** The `hf` engine passes `dtype=` to `pipeline`,
  the current argument name; if loading fails with an unexpected-keyword error, upgrade
  `transformers`.
- **Tokens in notebooks.** Saved notebook outputs end up in git. Read secrets from the environment
  or Colab *Secrets* only.

## 8. Exercises
1. ★ Replace `whisper-tiny` with `hf:openai/whisper-base` in the notebook. How do WER and RTFx change
   on the same six utterances?
   <details><summary>Hint</summary>Only the <code>load_backend(...)</code> line changes. Base has
   74M parameters vs 39M for tiny (Whisper paper, architecture table), so expect lower WER and
   lower RTFx on CPU.</details>
2. ★ Transcribe the same utterance twice in a row and compare `compute_seconds`. Why is the first
   call slower?
   <details><summary>Hint</summary>Warm-up: lazy initialization, memory allocation, kernel
   selection (and CUDA context creation on GPU). Benchmarks should discard a warm-up call.</details>
3. ★★ Write your own `Transcriber` without touching `src/`: subclass `BaseTranscriber`, implement
   `_run` to return the most frequent word of a fixed sentence, and pass it to
   `modern_asr.bench.runner.run_bench`. What WER does a constant output get?
   <details><summary>Hint</summary><code>run_bench(backend, "const", datasets()["librispeech-test-clean"], limit=5)</code>.
   A one-word hypothesis has at most one hit, so WER ≈ 1 − (hits / N): close to 100 %.</details>
4. ★★ Run `masr bench -m whisper-tiny -d librispeech-test-clean --limit 20` and compare with the
   8.4 % in `models.yaml`. Open the JSONL and find the utterance with the highest WER. Is it a
   recognition error or a normalization issue?
5. ★★★ Follow `.claude/skills/add-asr-model/SKILL.md` to add a small Hub model of your choice as a
   registry entry with `verified: false`, run the 20-utterance bench, and decide whether it deserves
   `verified: true`.

## 9. Check your understanding
1. What exactly must the `audio` argument of `transcribe` be?
2. What is the difference between `resolve_model("hf:openai/whisper-base")` and
   `load_backend("hf:openai/whisper-base")`?
3. A model reports RTFx = 0.5 on your laptop. Can it caption a live stream on that laptop?
4. Why does `iter_dataset` use `Audio(decode=False)` and decode the bytes itself?
5. Why is the WER of the same hypotheses so different with and without `normalize`?
6. What does `verified: true` in `models.yaml` promise, and what does it not promise?

<details><summary>Answers</summary>

1. A 1-D `np.float32` array of samples in [-1, 1], mono, at 16 kHz (`sample_rate`).
2. `resolve_model` only builds a `ModelSpec` (backend `hf`, model id `openai/whisper-base`); nothing
   is downloaded. `load_backend` instantiates the engine, which downloads and loads the weights.
3. No. RTFx 0.5 means one second of audio takes two seconds to process; it falls further behind
   every second. Real-time needs RTFx > 1 with margin (Lecture 09 adds latency on top).
4. To control decoding and resampling in one place (`load_audio` → 16 kHz mono float32) and to
   avoid an extra audio-decoding dependency inside `datasets`.
5. References and hypotheses use different conventions (case, punctuation, apostrophes). Without
   normalization those differences count as substitutions even when every word was recognized.
6. That this repo's benchmark ran the model and the YAML entry works, with the numbers in `notes`.
   It does not promise good accuracy on your data, nor that the numbers hold on other hardware,
   batch sizes or library versions.

</details>

## 10. Further reading
- ⭐ Radford, A., Kim, J. W., Xu, T., Brockman, G., McLeavey, C., Sutskever, I. (2023). *Robust
  Speech Recognition via Large-Scale Weak Supervision*. ICML 2023.
  [arXiv:2212.04356](https://arxiv.org/abs/2212.04356). The Whisper paper; model sizes in its
  model table.
- Panayotov, V., Chen, G., Povey, D., Khudanpur, S. (2015). *Librispeech: An ASR Corpus Based on
  Public Domain Audio Books*. ICASSP 2015. [DOI:10.1109/ICASSP.2015.7178964](https://doi.org/10.1109/ICASSP.2015.7178964).
- Conneau, A., Ma, M., Khanuja, S., Zhang, Y., Axelrod, V., Dalmia, S., Riesa, J., Rivera, C.,
  Bapna, A. (2022). *FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech*.
  IEEE Spoken Language Technology Workshop (SLT 2022). [arXiv:2205.12446](https://arxiv.org/abs/2205.12446).
- ⭐ The Open ASR Leaderboard paper (2025): [arXiv:2510.06961](https://arxiv.org/abs/2510.06961),
  and the leaderboard itself on Hugging Face (`hf-audio/open_asr_leaderboard`). Defines the
  evaluation mirror used by `librispeech-test-clean`.
- uv documentation: <https://docs.astral.sh/uv/>.
- Hugging Face `datasets` streaming guide: <https://huggingface.co/docs/datasets/stream>.
- Model landscape and sources for this course: [`docs/landscape-2026.md`](../../docs/landscape-2026.md).

## Vietnamese corner
- FLEURS `vi_vn` references (`transcription` column) are lower-case, without punctuation, and use
  the **old tone-placement style** ("hóa", not "hoà"), per `datasets.yaml`. `normalize(.., "vi")`
  maps both sides to one style so that "hòa"/"hoà" never count as errors.
- `normalize_vi` uses NFC, not NFKC, and **keeps diacritics**: "ma, má, mà, mả, mã, mạ" are six
  different words. Never strip tone marks to make WER look better.
- Vietnamese WER is computed on syllables (space-separated), so it is not directly comparable with
  English word-level WER. Report CER alongside it (the notebook prints both).
- Pass `language="vi"` to Whisper-family models. Small multilingual models are weak on Vietnamese
  (the repo measured 72 % WER for whisper-tiny on 20 FLEURS utterances); Lecture 12 covers
  Vietnamese-specific models such as PhoWhisper and fine-tuning. More in
  [`docs/vietnamese.md`](../../docs/vietnamese.md).

[Course index](../README.md) · [Lecture 01](../01_audio_features/README.md) →
