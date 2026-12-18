# %% [markdown]
# # Lecture 00 · Setup: lab
#
# Check your environment, tour the `modern_asr` registries, load **whisper-tiny** through the one
# `Transcriber` interface, stream three English (LibriSpeech test-clean) and three Vietnamese
# (FLEURS vi_vn) utterances from the Hugging Face Hub, transcribe them and score them with WER after
# text normalization. Runs on CPU in a few minutes; downloads ~150 MB of weights plus a few MB of audio.
#
# [Lecture text](https://github.com/tuandung222/modern-asr-lectures-winter-2026/blob/main/course/00_setup/README.md)

# %% [markdown]
# ## 0. Setup

# %%
import importlib.util
import subprocess
import sys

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

# %%
import os
import platform
import time
from importlib.metadata import PackageNotFoundError, version

import numpy as np
import torch

# Shared servers: PyTorch grabs every core by default; be a good neighbour.
torch.set_num_threads(min(8, os.cpu_count() or 1))
device = "cuda" if torch.cuda.is_available() else "cpu"


def pkg_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "not installed"


print("python      ", platform.python_version(), "on", platform.system(), platform.machine())
for name in ["modern-asr", "torch", "numpy", "transformers", "datasets", "soundfile", "scipy"]:
    print(f"{name:<12}", pkg_version(name))
print("device      ", device, f"({torch.cuda.get_device_name(0)})" if device == "cuda" else "")
print("CPU threads ", torch.get_num_threads())
print("HF cache    ", os.environ.get("HF_HOME", "~/.cache/huggingface (default)"))

# %% [markdown]
# **What to notice**
# - `modern-asr` needs Python ≥ 3.11 and torch ≥ 2.5; the `[hf]` extra adds `transformers` and
#   `datasets`. Colab already ships torch, so the setup cell never reinstalls it.
# - On a shared server, `HF_HOME` should point to a large shared volume, not your small home disk.

# %% [markdown]
# ## 1. Tour of the registries
#
# Models and datasets are described in two YAML files shipped inside the package
# (`src/modern_asr/configs/`). `models()` and `datasets()` parse them into dataclasses.

# %%
from modern_asr.registry import datasets, load_backend, models, resolve_model

reg = models()
print(f"{len(reg)} registered models\n")
print(f"{'key':<34}{'backend':<16}{'params':<8}{'verified':<9}languages")
for key, spec in reg.items():
    print(
        f"{key:<34}{spec.backend:<16}{spec.params:<8}{'yes' if spec.verified else '':<9}{spec.languages}"
    )

# %%
print(f"{'key':<26}{'path':<42}{'split':<12}{'lang':<5}verified")
for key, d in datasets().items():
    print(f"{key:<26}{d.path:<42}{d.split:<12}{d.lang:<5}{'yes' if d.verified else ''}")

# %% [markdown]
# A model reference is either a registry key or `"<backend>:<model_id>"`. Resolving a reference does
# not download anything; only `load_backend` does.

# %%
for ref in ["whisper-tiny", "hf:openai/whisper-base", "faster_whisper:large-v3-turbo"]:
    spec = resolve_model(ref)
    print(f"{ref:<32} -> backend={spec.backend!r:<18} model_id={spec.model_id!r}")

try:
    resolve_model("my-favourite-model")
except KeyError as err:
    print("\nunknown reference ->", err)

# %% [markdown]
# **What to notice**
# - `verified: yes` means this repo actually benchmarked the entry; everything else comes from model
#   cards and may need fixing. Treat unverified rows as "should work", not "works".
# - Ad-hoc references (`hf:...`) let you try any Hub model without editing YAML.

# %% [markdown]
# ## 2. The `Transcriber` interface, with no model at all
#
# Every engine takes **16 kHz mono float32** audio and returns a `Transcript`. The `dummy` backend
# shows the contract without downloading anything.

# %%
from modern_asr.backends.base import Transcriber, Transcript

dummy = load_backend("dummy")
one_second = np.zeros(16_000, dtype=np.float32)
out = dummy.transcribe(one_second)
print(type(out).__name__, "|", out.text, "| audio_seconds =", out.audio_seconds)
print("dummy is a Transcriber:", isinstance(dummy, Transcriber))
assert isinstance(out, Transcript)

# %% [markdown]
# ## 3. Load whisper-tiny
#
# `load_backend("whisper-tiny")` resolves the registry key to the `hf` backend, which wraps a
# `transformers` ASR pipeline (fp16 on CUDA, fp32 on CPU). First call downloads ~150 MB.

# %%
t0 = time.perf_counter()
asr = load_backend("whisper-tiny")
print(f"loaded {asr.model_id} with backend '{asr.name}' in {time.perf_counter() - t0:.1f}s")

# A synthetic sanity check: 1 s of a 440 Hz tone. Whisper may return "" or a hallucinated word.
tone = (0.1 * np.sin(2 * np.pi * 440 * np.arange(16_000) / 16_000)).astype(np.float32)
print("tone ->", repr(asr.transcribe(tone, language="en").text))

# %% [markdown]
# **What to notice**: a model that "transcribes" a pure tone into words is hallucinating. Whisper
# is known for this on non-speech input (Lecture 04 and Lecture 10 deal with it via VAD).

# %% [markdown]
# ## 4. Stream three English utterances and transcribe them
#
# `iter_dataset` opens the dataset with `streaming=True` and decodes audio itself
# (soundfile/ffmpeg), so nothing big is written to disk.

# %%
from modern_asr.bench.runner import iter_dataset
from modern_asr.metrics import wer, word_counts
from modern_asr.text import normalize

first_audio: dict[str, np.ndarray] = {}  # kept for the optional audio player below


def run(dataset_key: str, n: int = 3) -> tuple[list[str], list[str], float, float]:
    spec = datasets()[dataset_key]
    refs, hyps, audio_s, compute_s = [], [], 0.0, 0.0
    try:
        for utt in iter_dataset(spec, limit=n):
            out = asr.transcribe(utt.audio, language=spec.lang)
            first_audio.setdefault(dataset_key, utt.audio)
            refs.append(utt.text)
            hyps.append(out.text)
            audio_s += out.audio_seconds
            compute_s += out.compute_seconds
            print(f"[{utt.id}] {out.audio_seconds:.1f}s audio, RTFx {out.rtfx:.1f}")
            print("  REF:", utt.text)
            print("  HYP:", out.text)
    except Exception as err:  # network / Hub hiccups should not kill the whole notebook
        print(f"could not stream {dataset_key}: {type(err).__name__}: {err}")
        print("check your internet connection or https://huggingface.co/datasets/" + spec.path)
    return refs, hyps, audio_s, compute_s


en_refs, en_hyps, en_audio, en_compute = run("librispeech-test-clean")

# %% [markdown]
# ## 5. Score: why normalization matters
#
# The references in this mirror are lower case without punctuation; Whisper writes cased,
# punctuated text ("Yesterday, you were…"). Without normalization, every capital letter next to a
# comma turns a correct word into an error.


# %%
def norm_en(s: str) -> str:
    return normalize(s, "en")


if en_refs:
    raw = wer(en_refs, en_hyps)
    normed = wer(en_refs, en_hyps, normalizer=norm_en)
    counts = word_counts(en_refs, en_hyps, normalizer=norm_en)
    print(f"WER without normalization: {raw:.1%}")
    print(
        f"WER with normalize(.., 'en'): {normed:.1%}  "
        f"(S={counts.substitutions}, D={counts.deletions}, I={counts.insertions}, N={counts.ref_len})"
    )
    print(f"RTFx over {en_audio:.1f}s of audio: {en_audio / max(en_compute, 1e-9):.1f}")
    print("\nexample normalized pair:")
    print("  ", norm_en(en_refs[0]))
    print("  ", norm_en(en_hyps[0]))

# %% [markdown]
# **What to notice**
# - The two WERs differ by a lot: the un-normalized number measures casing and punctuation, not
#   recognition. Always say which normalizer you used.
# - Three utterances is a smoke test, not a benchmark. The repo's 20-utterance CPU run gave 8.4 % WER
#   for whisper-tiny on test-clean (see `models.yaml`); your three may land anywhere near that.

# %% [markdown]
# ## 6. Three Vietnamese utterances (FLEURS vi_vn)


# %%
def norm_vi(s: str) -> str:
    return normalize(s, "vi")


vi_refs, vi_hyps, vi_audio, vi_compute = run("fleurs-vi")
if vi_refs:
    print(f"\nWER (vi, normalized): {wer(vi_refs, vi_hyps, normalizer=norm_vi):.1%}")
    from modern_asr.metrics import cer

    print(f"CER (vi, normalized): {cer(vi_refs, vi_hyps, normalizer=norm_vi):.1%}")

# %% [markdown]
# **What to notice**
# - whisper-tiny is weak on Vietnamese (the repo measured 72 % WER on 20 FLEURS utterances). Tiny
#   multilingual models spread 39 M parameters over 99 languages; Lecture 12 fixes this with
#   Vietnamese-specific models and fine-tuning.
# - `normalize(.., "vi")` keeps diacritics: dropping a tone mark is a real error in Vietnamese.
#   It only unifies Unicode (NFC) and tone placement (`hòa` vs `hoà`).

# %% [markdown]
# ## 7. Optional: listen (Colab / Jupyter only)

# %%
try:
    from IPython.display import Audio, display

    for key, audio in first_audio.items():
        print(key)
        display(Audio(audio, rate=16_000))
except Exception as err:  # plain `python` has no display; that's fine
    print("audio player skipped:", type(err).__name__)

# %% [markdown]
# ## 8. The same thing from the command line
#
# These lines are live in the notebook and inert when this file runs as plain Python.

# %%
# `masr` is the installed console script; `python -m modern_asr.cli` is the same program and also
# works when the package is only on PYTHONPATH. In a terminal: `masr models`, `masr datasets`, ...
import tempfile

RUNS_DIR = tempfile.mkdtemp(
    prefix="masr_runs_"
)  # /tmp on Colab; a private (0700) temp dir elsewhere
# !{sys.executable} -m modern_asr.cli models
# !{sys.executable} -m modern_asr.cli datasets
# !{sys.executable} -m modern_asr.cli bench -m whisper-tiny -d librispeech-test-clean --limit 3 --out-dir {RUNS_DIR}

# %% [markdown]
# ## Exercises
#
# See [Lecture 00 · Exercises](https://github.com/tuandung222/modern-asr-lectures-winter-2026/blob/main/course/00_setup/README.md#8-exercises):
# swap in `hf:openai/whisper-base`, compare RTFx on CPU vs GPU, and write your own `Transcriber`.
