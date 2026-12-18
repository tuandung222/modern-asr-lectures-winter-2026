# Lecture & notebook style guide

_Last updated: 2026-12-18 22:50 (GMT+7)_

Every lecture lives in `course/NN_slug/README.md` (GitHub renders it as the folder page) and has a
companion notebook built from `notebooks/py/NN_slug.py` into `notebooks/NN_slug.ipynb`
(`python scripts/build_notebooks.py`). Write in English; clear, direct, no filler.

## Lecture skeleton (keep the headings, in this order)

```markdown
# Lecture NN · <Title>

> **Level** beginner | intermediate | advanced · **Time** ~X h (reading + lab) ·
> **Prerequisites** Lecture AA, BB · **Runtime** CPU | GPU (T4 is enough) · _Last updated: YYYY-MM-DD HH:MM (GMT+7)_

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/NN_slug.ipynb)

## Learning objectives
3-6 bullet points, each starting with a verb ("Derive...", "Implement...", "Measure...").

## 1. Motivation
Why this topic exists; the problem the previous lecture left open.

## 2..k. Core sections (numbered)
Concepts with math in GitHub LaTeX ($...$ inline, $$...$$ display), Mermaid diagrams where a picture
helps, small tables. Every algorithm that exists in `src/modern_asr` gets a "Code walkthrough"
subsection that quotes the key 5-20 lines (as a fenced block with its repo path) and explains them.

## k+1. Lab
What the notebook does, step by step, and the equivalent CLI commands (`masr ...`). Expected
outputs/ranges when known; say "results vary" when not measured.

## k+2. Common pitfalls
Bullet list of real mistakes and how to detect them.

## k+3. Exercises
Numbered, with difficulty tags (★, ★★, ★★★). Hints/solutions inside
<details><summary>Hint</summary>...</details>.

## k+4. Check your understanding
4-6 short questions; answers in a single <details> block.

## k+5. Further reading
Full references: Authors (year). *Title*. Venue. arXiv/DOI link. Mark the 1-2 most important with ⭐.

## Vietnamese corner (only where relevant)
What changes for Vietnamese (diacritics, tone placement, data, dialects).
```

Navigation footer on the last line: `← [Lecture AA](../AA_slug/README.md) · [Course index](../README.md) · [Lecture BB](../BB_slug/README.md) →`

## Facts, numbers, honesty
- Only cite numbers you can attribute (paper table, model card). Give the source inline.
- Anything about 2026 models: say "per the model card / release post" and keep the date; never
  invent WERs, parameter counts, dates or API signatures.
- Prefer the repo's own code and well-known stable APIs. If a third-party API is uncertain, check its
  official README; if still unsure, write the cell so a failure prints a clear message and links docs.

## Notebook source format (`notebooks/py/NN_slug.py`)

```python
# colab: gpu            <- only if the notebook needs a GPU; omit for CPU notebooks
# %% [markdown]
# # Lecture NN · Title: lab
# One-paragraph summary + link to the lecture:
# [Lecture text](https://github.com/tuandung222/modern-asr-lectures-winter-2026/blob/main/course/NN_slug/README.md)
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
import torch

...
```

Rules:
- Cells start with `# %%` (code) or `# %% [markdown]`. Markdown lines start with `# `.
- Shell/magic lines are written commented (`# !pip ...`, `# %time ...`): they become live in the
  .ipynb and stay inert when the .py runs as plain Python.
- The setup cell above is mandatory and must stay plain Python (no `!pip`): the notebooks are
  pre-executed on a Linux GPU server where `modern_asr` is already importable, so installs must be
  skipped when the package exists. Extra third-party packages: install them the same way, guarded by
  `importlib.util.find_spec("<module>") is None`.
- The setup cell installs the repo with only the extras it needs (`[hf]`, `[serve]`,
  `[faster-whisper]`, `[sherpa]`; NeMo: `!pip install -q "nemo_toolkit[asr]"`). Colab already has
  torch; never reinstall or pin torch.
- Must run top to bottom on a fresh Colab runtime; CPU notebooks must also run as
  `python notebooks/py/NN_slug.py` on a laptop (so: no `display()`-only logic, guard plots with
  matplotlib which Colab has; plots are fine, they just don't show in plain Python).
- Notebooks are executed top to bottom on an H100 server *and* must fit a free Colab T4 (16 GB VRAM,
  12 GB RAM). Pick the device with `"cuda" if torch.cuda.is_available() else "cpu"`.
- Downloads: total model weights per notebook ≤ ~3 GB; no full datasets. Avoid NeMo unless the lecture
  is about a NeMo-only model; if used, put it in an optional final section guarded by try/except.
- Keep runtime small: < 10 min on CPU (CPU notebooks) or on a free T4 (GPU notebooks). Use
  `--limit`-style small slices, `whisper-tiny`/`-base` where the point is the method.
- Data: stream from the Hub (`modern_asr.bench.runner.iter_dataset`) or synthesize; no big downloads;
  write outputs to `/content` (Colab) or a temp dir.
- No secrets. If a gated model needs a token, use `from google.colab import userdata` with a clear
  note, guarded by try/except so the rest still runs.
- Each section ends with a short "What to notice" markdown cell. End with "Exercises" pointing to the
  lecture.

## Repo APIs you can rely on (all tested)
```python
from modern_asr.audio import load_audio, log_mel, mel_filterbank, spec_augment, stft_naive, resample
from modern_asr.audio.features import power_spectrogram, hz_to_mel, mel_to_hz
from modern_asr.losses import ctc_loss, ctc_loss_single, rnnt_loss_single, rnnt_loss_bruteforce
from modern_asr.decoding import (
    greedy_decode,
    prefix_beam_search,
)  # (log_probs np (T,C), beam_size, blank, lm, lm_weight, length_bonus)
from modern_asr.models import (
    ConformerCTC,
    chunk_attention_mask,
)  # ConformerCTC(vocab, n_mels, d_model, n_layers, heads, chunk_size, left_chunks)
from modern_asr.data.toy import (
    ToneSpeech,
    ids_to_text,
    ALPHABET,
)  # ToneSpeech(seed).sample()/batch(size, n_mels)
from modern_asr.labs.toy_ctc import (
    train_toy_ctc,
)  # -> ToyResult(final_loss, greedy_ser, beam_ser, seconds, examples)
from modern_asr.metrics import wer, cer, align, word_counts, char_counts
from modern_asr.text import normalize, normalize_en, normalize_vi
from modern_asr.registry import (
    load_backend,
    models,
    datasets,
    resolve_model,
)  # load_backend("whisper-tiny") / ("hf:openai/whisper-base")
from modern_asr.backends.base import (
    Transcript,
    Segment,
    BaseTranscriber,
)  # backend.transcribe(audio_16k_f32, language="vi") -> Transcript(.text,.segments,.rtfx)
from modern_asr.streaming import (
    StreamingSession,
    StreamingConfig,
    LocalAgreement,
    EnergyVAD,
    Endpointer,
)
from modern_asr.bench.runner import (
    iter_dataset,
    run_bench,
)  # iter_dataset(datasets()["fleurs-vi"], limit=20) -> Utterance(id, audio, text)
from modern_asr.serve.app import create_app  # FastAPI app; fastapi.testclient works in notebooks
```
Registered datasets: `librispeech-test-clean`, `librispeech-test-other`, `earnings22`, `fleurs-vi`.
Verified so far: whisper-tiny (LibriSpeech clean 20 utts WER 8.4%; FLEURS-vi 20 utts WER 72%, CPU).
