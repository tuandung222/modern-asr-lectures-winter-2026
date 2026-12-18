# colab: gpu
# %% [markdown]
# # Lecture 10 · Long-form audio, timestamps and forced alignment: lab
#
# We build a ~4-minute "audiobook" clip from consecutive LibriSpeech utterances (so we know the
# reference text and where every sentence starts), then transcribe it four ways: naive fixed 30 s
# chunks, VAD-segmented chunks, the `transformers` chunked pipeline, and Whisper's sequential
# long-form decoding. We compare WER and wall time, look at where the errors come from, inspect
# segment timestamps, and finally implement **CTC forced alignment from scratch** (Viterbi over a
# wav2vec 2.0 model's log-probabilities) to get word timestamps.
#
# GPU recommended (whisper-small, ~1 min). On CPU it falls back to whisper-tiny (a few minutes).
#
# [Lecture text](https://github.com/tuandung222/modern-asr-lectures-winter-2026/blob/main/course/10_long_form/README.md)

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
import tempfile
import time
from pathlib import Path

import matplotlib

if "ipykernel" not in sys.modules:  # plain `python 10_long_form.py`: draw off-screen, never block
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from modern_asr.audio import log_mel
from modern_asr.bench.runner import iter_dataset
from modern_asr.metrics import wer
from modern_asr.registry import DatasetSpec, load_backend
from modern_asr.streaming import EnergyVAD
from modern_asr.text import normalize_en

device = "cuda" if torch.cuda.is_available() else "cpu"
SR = 16_000
MODEL = "hf:openai/whisper-small" if device == "cuda" else "whisper-tiny"
ALIGN_MODEL = "facebook/wav2vec2-base-960h"  # English CTC model (characters), ~0.4 GB
START_ROW, TARGET_S = 15, 240.0  # where the clip starts in the dataset, and how long it should be
OUT = (
    Path("/content") if Path("/content").is_dir() else Path(tempfile.gettempdir())
) / "masr_lab10"
OUT.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 160)
pd.set_option("display.max_colwidth", 70)
print(f"device={device}  model={MODEL}  figures -> {OUT}")


def show(fig, name: str) -> None:
    fig.savefig(OUT / f"{name}.png", dpi=110, bbox_inches="tight")
    if "ipykernel" in sys.modules:
        plt.show()
    else:
        plt.close(fig)


# %% [markdown]
# ## 1. A long-form clip with known ground truth
#
# `hf-internal-testing/librispeech_asr_dummy` holds 73 consecutive utterances of one LibriSpeech
# speaker (three book chapters, one 9 MB parquet file). Concatenating consecutive utterances with
# short pauses gives continuous read speech, like an audiobook or a lecture recording, and we keep
# each sentence's start/end time as ground truth.

# %%
LS_DUMMY = DatasetSpec(
    key="librispeech-dummy",
    path="hf-internal-testing/librispeech_asr_dummy",
    config="clean",
    split="validation",
    text="text",
    lang="en",
)
all_utts = list(iter_dataset(LS_DUMMY))
rng = np.random.default_rng(0)
pieces, truth, t = [], [], 0.0
for u in all_utts[START_ROW:]:
    if t >= TARGET_S:
        break
    pause = float(rng.uniform(0.2, 0.6))  # natural sentence pause
    truth.append({"id": u.id, "start_s": t, "end_s": t + u.audio.size / SR, "text": u.text})
    noise = (10 ** (-65 / 20) * rng.standard_normal(int(pause * SR))).astype(np.float32)
    pieces += [u.audio.astype(np.float32), noise]
    t += u.audio.size / SR + pause
clip = np.concatenate(pieces)
truth = pd.DataFrame(truth)
clip_utts = all_utts[START_ROW : START_ROW + len(truth)]
REF = " ".join(truth.text)
CLIP_S = clip.size / SR
print(
    f"clip: {CLIP_S:.1f} s ({CLIP_S / 60:.1f} min), {len(truth)} sentences, {len(REF.split())} words"
)
print(truth.head(5)[["id", "start_s", "end_s", "text"]].round(2).to_string(index=False))

# %% [markdown]
# ## 2. Strategy A: naive fixed 30 s chunks
#
# Whisper sees 30 s at a time, so the simplest long-form recipe is to cut every 30 s, transcribe
# each piece independently and join the texts. Every cut that lands inside a word damages it.

# %%
backend = load_backend(
    MODEL, device=device
)  # explicit device (else the hf engine may pick "mps" on a Mac)
backend.transcribe(clip[: 5 * SR], language="en")  # warm-up: model load, CUDA kernels


def transcribe_bounds(audio, bounds):
    texts = []
    for s, e in bounds:
        texts.append(backend.transcribe(audio[int(s * SR) : int(e * SR)], language="en").text)
    return texts


def score(hyp: str) -> float:
    return wer(REF, hyp, normalize_en)


results = []
fixed = [(s, min(s + 30.0, CLIP_S)) for s in np.arange(0.0, CLIP_S, 30.0)]
t0 = time.perf_counter()
texts_a = transcribe_bounds(clip, fixed)
wall = time.perf_counter() - t0
results.append(
    {
        "strategy": "A. fixed 30 s chunks",
        "calls": len(fixed),
        "wer": score(" ".join(texts_a)),
        "wall_s": wall,
    }
)
print(results[-1])

# %% [markdown]
# ## 3. Strategy B: VAD segmentation (cut in pauses, merge up to 28 s)
#
# Find pauses with the energy VAD, place candidate cuts in the middle of every pause ≥ 0.3 s, and
# greedily grow each segment to the last cut that keeps it ≤ 28 s (hard cut only if no pause fits).
# This is the "cut & merge" idea used by WhisperX-style pipelines, with a teaching-grade VAD.


# %%
def vad_segments(audio, max_s=28.0, min_gap_s=0.3, threshold_db=-40.0):
    vad = EnergyVAD(SR, threshold_db=threshold_db)
    speech = vad.speech_frames(audio)
    fs = vad.frame_ms / 1000
    cuts, k = [], 0
    while k < speech.size:  # middle of every silence run of at least min_gap_s
        if speech[k]:
            k += 1
            continue
        j = k
        while j < speech.size and not speech[j]:
            j += 1
        if (j - k) * fs >= min_gap_s:
            cuts.append((k + j) / 2 * fs)
        k = j
    total = audio.size / SR
    bounds, start = [], 0.0
    while total - start > max_s:
        inside = [c for c in cuts if start < c <= start + max_s]
        end = inside[-1] if inside else start + max_s  # last pause that fits, else a hard cut
        bounds.append((start, end))
        start = end
    bounds.append((start, total))
    return bounds


vad_bounds = vad_segments(clip)
t0 = time.perf_counter()
texts_b = transcribe_bounds(clip, vad_bounds)
wall = time.perf_counter() - t0
results.append(
    {
        "strategy": "B. VAD cut & merge (≤28 s)",
        "calls": len(vad_bounds),
        "wer": score(" ".join(texts_b)),
        "wall_s": wall,
    }
)
print(results[-1])
print("segment lengths (s):", [round(e - s, 1) for s, e in vad_bounds])


# %%
def inside_speech(t_cut: float) -> bool:
    """True if a cut time falls inside a sentence (not in a pause between sentences)."""
    return bool(((truth.start_s + 0.05 < t_cut) & (t_cut < truth.end_s - 0.05)).any())


for name, bounds in (("A fixed", fixed), ("B VAD", vad_bounds)):
    cuts = [e for _, e in bounds[:-1]]
    print(
        f"{name:8s}: {sum(inside_speech(c) for c in cuts)}/{len(cuts)} cuts fall inside a sentence"
    )

print("\nWhat a fixed cut does to the text (end of chunk i | start of chunk i+1):")
for i in range(min(3, len(texts_a) - 1)):
    print(f"  ...{' '.join(texts_a[i].split()[-6:])}  |  {' '.join(texts_a[i + 1].split()[:6])}...")

# %%
fig, ax = plt.subplots(figsize=(14, 3))
env_t = np.arange(clip.size // 4800) * 0.3
env = np.sqrt((clip[: env_t.size * 4800].reshape(-1, 4800) ** 2).mean(1))
ax.plot(env_t, 20 * np.log10(env + 1e-10), color="0.4", lw=0.8)
for _, r in truth.iterrows():
    ax.axvspan(r.start_s, r.end_s, color="tab:blue", alpha=0.08)
for _, e in fixed[:-1]:
    ax.axvline(e, color="tab:red", ls="--", lw=1.2)
for _, e in vad_bounds[:-1]:
    ax.axvline(e, color="tab:green", lw=1.2)
ax.set(
    xlabel="time (s)",
    ylabel="level (dBFS)",
    xlim=(0, CLIP_S),
    title="sentences (blue), fixed 30 s cuts (red dashed), VAD cuts (green)",
)
show(fig, "01_cuts")

# %% [markdown]
# **What to notice.** Fixed cuts land wherever they land, mostly inside sentences; the words at the
# boundary get deleted, duplicated or hallucinated, and the decoder loses the previous context.
# VAD cuts sit in pauses, so each segment is a complete stretch of speech (a VAD cut "inside a
# sentence" is still in a pause of at least 0.3 s, between two words).

# %% [markdown]
# ## 4. Strategy C: the `transformers` pipeline
#
# - **C1, chunked** (`chunk_length_s=30`): overlapping 30 s windows (stride = `chunk_length_s / 6`
#   on each side by default), decoded *in parallel* (`batch_size`) and stitched on the overlaps
#   using timestamps. Fast; transformers warns it is experimental for seq2seq models.
# - **C2, sequential long-form**: no `chunk_length_s`, audio longer than 30 s, `return_timestamps=True`.
#   Whisper decodes a 30 s window, then slides the window to the last predicted timestamp (the
#   algorithm from the Whisper paper). This is what `HFTranscriber` does for audio > 30 s.

# %%
GEN = {"language": "en", "task": "transcribe"}
try:
    t0 = time.perf_counter()
    out = backend.pipe(
        {"raw": clip.copy(), "sampling_rate": SR},
        chunk_length_s=30,
        batch_size=8,
        return_timestamps=True,
        ignore_warning=True,
        generate_kwargs=GEN,
    )
    wall = time.perf_counter() - t0
    results.append(
        {
            "strategy": "C1. pipeline chunk_length_s=30",
            "calls": None,
            "wer": score(out["text"]),
            "wall_s": wall,
        }
    )
    print(results[-1])
except Exception as e:  # API drift: see the ASR pipeline docs
    print("chunked pipeline failed:", repr(e))
    print(
        "docs: https://huggingface.co/docs/transformers/main_classes/pipelines#transformers.AutomaticSpeechRecognitionPipeline"
    )

t0 = time.perf_counter()
seq = backend.transcribe(
    clip, language="en"
)  # > 30 s -> return_timestamps=True -> sequential long-form
wall = time.perf_counter() - t0
results.append(
    {
        "strategy": "C2. Whisper sequential long-form",
        "calls": None,
        "wer": score(seq.text),
        "wall_s": wall,
    }
)

res = pd.DataFrame(results)
res["rtfx"] = CLIP_S / res.wall_s
res["wer"] = (100 * res.wer).round(2)
print(f"\n{CLIP_S:.0f} s of audio, model {MODEL}, device {device}")
print(res.round(2).to_string(index=False))

# %% [markdown]
# **What to notice** (numbers vary by model and hardware).
# - A usually has the worst WER: boundary damage. B fixes most of it with a VAD costing microseconds.
# - C1 batches its overlapping windows, which pays off on a GPU; on a CPU batching brings little
#   and the overlaps add work, so it can be the slowest. C2 is sequential (one window after
#   another), but each window starts at a clean timestamp and keeps the decoder's context.
# - B and C2 are usually close; which one wins depends on the model and the audio. On clean read
#   speech with clear pauses, a VAD is hard to beat.
# - All strategies share the same normalizer, so differences are about segmentation, not spelling.
#   (`normalize_en` does not map "Mr." to "mister"; that costs every strategy equally.)

# %% [markdown]
# ## 5. Timestamps from Whisper
#
# Whisper predicts timestamp tokens (0.02 s resolution) at segment boundaries; the pipeline returns
# them as `chunks`, which `HFTranscriber` turns into `Segment(start, end, text)`. They are segment
# level and approximate. Do they put a boundary where our sentences really start?

# %%
seg = pd.DataFrame([s.__dict__ for s in seq.segments])
if len(seg):
    print(seg.head(10).round(2).to_string(index=False))
    # for every true sentence start: distance to the closest Whisper segment boundary
    err = np.array([np.abs(seg.start.to_numpy() - t0).min() for t0 in truth.start_s])
    print(f"\n{len(seg)} Whisper segments for {len(truth)} sentences")
    print(
        f"sentence start -> nearest segment start: median {np.median(err):.2f} s, "
        f"within 0.3 s for {np.mean(err <= 0.3):.0%} of sentences, worst {err.max():.2f} s"
    )

    fig, ax = plt.subplots(figsize=(14, 2.2))
    for _, r in truth.iterrows():
        ax.barh(1, r.end_s - r.start_s, left=r.start_s, color="tab:blue", alpha=0.6)
    for _, s in seg.iterrows():
        ax.barh(0, s.end - s.start, left=s.start, color="tab:orange", alpha=0.6, edgecolor="k")
    ax.set(
        yticks=[0, 1],
        yticklabels=["Whisper segments", "true sentences"],
        xlabel="time (s)",
        xlim=(0, CLIP_S),
    )
    show(fig, "02_segments")
else:
    print(
        "no segments returned (check the transformers version: return_timestamps=True should yield chunks)"
    )

# %% [markdown]
# **What to notice.** Whisper's segments do not follow sentences: long sentences are split in the
# middle (phrase-sized segments), segments tile the audio (each starts where the previous one ended,
# pauses included), and boundaries are approximate. In our whisper-tiny CPU run only 15% of sentence
# starts had a segment boundary within 0.3 s; check what your model does. For subtitles or for cutting training data we need word-level
# times we can trust: forced alignment.

# %% [markdown]
# ## 6. CTC forced alignment from scratch
#
# Given audio **and** its transcript, find the most likely monotonic path through the CTC lattice
# (the same lattice as in Lecture 02, but with max instead of sum: Viterbi). States are the
# transcript's tokens with blanks interleaved, `∅ y1 ∅ y2 ∅ … yL ∅`; from state *s* the path can
# stay, move to *s+1*, or skip a blank to *s+2* when the two labels differ.
#
# We use `facebook/wav2vec2-base-960h` (English characters, `|` = word boundary, one output frame
# every 20 ms).

# %%
from transformers import AutoModelForCTC, AutoProcessor

proc = AutoProcessor.from_pretrained(ALIGN_MODEL)
ctc = AutoModelForCTC.from_pretrained(ALIGN_MODEL).to(device).eval()
vocab = proc.tokenizer.get_vocab()
BLANK = proc.tokenizer.pad_token_id  # wav2vec2 CTC uses <pad> as the blank
DELIM = proc.tokenizer.word_delimiter_token  # "|"
id2tok = {i: s for s, i in vocab.items()}

align_utt = next(u for u in clip_utts if 8 <= len(u.text.split()) <= 16)
audio = align_utt.audio.astype(np.float32)
inputs = proc.feature_extractor(audio, sampling_rate=SR, return_tensors="pt")
with torch.inference_mode():
    logits = ctc(inputs.input_values.to(device)).logits[0].float()
log_probs = torch.log_softmax(logits, dim=-1).cpu().numpy()  # (T, C)
FRAME_S = audio.size / SR / log_probs.shape[0]
print(
    f"utterance {align_utt.id}: {audio.size / SR:.2f} s -> {log_probs.shape[0]} frames of {1000 * FRAME_S:.1f} ms"
)
print("text:", align_utt.text)


# %%
def ctc_forced_align(log_probs: np.ndarray, tokens: list[int], blank: int = 0):
    """Viterbi over the CTC lattice. Returns the best state per frame, the extended label
    sequence and the path log-probability."""
    T = log_probs.shape[0]
    ext = np.full(2 * len(tokens) + 1, blank)
    ext[1::2] = tokens
    S = ext.size
    can_skip = np.zeros(S, dtype=bool)  # s-2 -> s allowed: s is a label different from label s-2
    can_skip[2:] = (ext[2:] != blank) & (ext[2:] != ext[:-2])
    emit = log_probs[:, ext]  # (T, S)
    dp = np.full((T, S), -np.inf)
    back = np.zeros((T, S), dtype=np.int64)  # 0 = stay, 1 = from s-1, 2 = from s-2
    dp[0, 0], dp[0, 1] = emit[0, 0], emit[0, 1]
    for t in range(1, T):
        cand = np.full((3, S), -np.inf)
        cand[0] = dp[t - 1]
        cand[1, 1:] = dp[t - 1, :-1]
        cand[2, 2:] = np.where(can_skip[2:], dp[t - 1, :-2], -np.inf)
        back[t] = cand.argmax(axis=0)
        dp[t] = cand[back[t], np.arange(S)] + emit[t]
    s = S - 1 if dp[-1, S - 1] >= dp[-1, S - 2] else S - 2  # end in the last label or final blank
    score = dp[-1, s]
    if not np.isfinite(score):
        raise ValueError("no valid alignment: audio too short for this transcript")
    path = np.empty(T, dtype=np.int64)
    for t in range(T - 1, -1, -1):
        path[t] = s
        s -= back[t, s]
    assert path[0] in (0, 1)
    return path, ext, score


words = align_utt.text.upper().split()
target = DELIM.join(words)
missing = sorted({c for c in target if c not in vocab})
assert not missing, f"characters not in the CTC vocabulary: {missing}"
tokens = [vocab[c] for c in target]
path, ext, score = ctc_forced_align(log_probs, tokens, BLANK)
print(f"{len(tokens)} tokens, {ext.size} lattice states, path log-prob {score:.1f}")

# token index -> frames on which the path sits in that token's state
token_frames: dict[int, list[int]] = {}
for t_, s_ in enumerate(path):
    if s_ % 2 == 1:
        token_frames.setdefault((s_ - 1) // 2, []).append(t_)

rows, pos = [], 0
for w in words:
    first, last = pos, pos + len(w) - 1
    f0, f1 = token_frames[first][0], token_frames[last][-1] + 1
    frames_w = [f for i in range(first, last + 1) for f in token_frames[i]]
    conf = float(
        np.mean([log_probs[f, tokens[i]] for i in range(first, last + 1) for f in token_frames[i]])
    )
    rows.append(
        {
            "word": w,
            "start_s": f0 * FRAME_S,
            "end_s": f1 * FRAME_S,
            "frames": len(frames_w),
            "mean_logp": conf,
        }
    )
    pos = last + 2  # skip the "|" delimiter
aligned = pd.DataFrame(rows)
print(aligned.round(3).to_string(index=False))

# %%
spec = log_mel(torch.from_numpy(audio)).numpy()  # (80, frames), 10 ms hop
fig, axes = plt.subplots(2, 1, figsize=(14, 7), gridspec_kw={"height_ratios": [1.2, 1]})
axes[0].imshow(
    spec, origin="lower", aspect="auto", cmap="magma", extent=(0, audio.size / SR, 0, spec.shape[0])
)
for _, r in aligned.iterrows():
    axes[0].axvline(r.start_s, color="white", lw=1)
    axes[0].axvline(r.end_s, color="cyan", lw=0.8, ls="--")
    axes[0].text(
        (r.start_s + r.end_s) / 2,
        spec.shape[0] + 1,
        r.word.lower(),
        ha="center",
        va="bottom",
        fontsize=8,
        rotation=45,
    )
axes[0].set_ylabel("mel bin")
axes[0].set_title(
    "log-mel spectrogram with forced-aligned words (white = start, cyan = end)", pad=34
)
emit = log_probs[:, ext].T  # (S, T)
axes[1].imshow(
    emit,
    origin="lower",
    aspect="auto",
    cmap="viridis",
    vmin=-20,
    vmax=0,
    extent=(0, log_probs.shape[0] * FRAME_S, -0.5, ext.size - 0.5),
)
axes[1].plot((np.arange(path.size) + 0.5) * FRAME_S, path, color="red", lw=1.2)
axes[1].set(
    xlabel="time (s)",
    ylabel="lattice state (∅ y1 ∅ y2 …)",
    title="log P(state label | frame) and the Viterbi path (red)",
)
show(fig, "03_forced_alignment")

# %% [markdown]
# Sanity check: greedy CTC decoding (argmax per frame, collapse repeats, drop blanks) gives a
# transcript *and* rough word times without knowing the text. Forced alignment should agree with it
# where greedy decoding is right, and it still works where greedy decoding makes mistakes.

# %%
best = log_probs.argmax(-1)
greedy_chars, prev = [], None
for t_, c in enumerate(best):
    if c != prev and c != BLANK:
        greedy_chars.append((id2tok[int(c)], t_))
    prev = c
greedy_words, cur = [], []
for ch, t_ in greedy_chars + [(DELIM, None)]:
    if ch == DELIM:
        if cur:
            greedy_words.append(
                ("".join(c for c, _ in cur), cur[0][1] * FRAME_S, (cur[-1][1] + 1) * FRAME_S)
            )
        cur = []
    else:
        cur.append((ch, t_))
greedy_text = " ".join(w for w, _, _ in greedy_words)
print("greedy:", greedy_text)
print(f"greedy WER vs reference: {wer(align_utt.text, greedy_text, normalize_en):.1%}")
if len(greedy_words) == len(aligned):
    cmp = aligned[["word", "start_s"]].copy()
    cmp["greedy_word"] = [w for w, _, _ in greedy_words]
    cmp["greedy_start_s"] = [s for _, s, _ in greedy_words]
    cmp["diff_ms"] = 1000 * (cmp.start_s - cmp.greedy_start_s)
    print(cmp.round(3).to_string(index=False))
else:
    print(
        "different word counts: compare by eye, the forced alignment is the one tied to the reference"
    )

# %% [markdown]
# **What to notice.**
# - The path is monotonic and every character gets at least one frame; CTC "spikes" make a
#   character occupy only a frame or two, so a word's *end* is less precise than its *start*
#   (blank frames between words are ambiguous). Production aligners add padding or model blanks.
# - `mean_logp` per word is a cheap confidence score: very low values flag transcript errors, which
#   is how forced alignment is used to clean training data (Lecture 12).
# - Long recordings: run the CTC model on overlapping windows, concatenate the frame log-probs,
#   and align the whole text in one Viterbi pass (memory O(T·S): use a banded or chunked variant).

# %% [markdown]
# ## 7. Diarization (who spoke when): pointers only
#
# Our clip has one speaker, so there is nothing to diarize. To try it on your own multi-speaker
# audio, pyannote's pipeline needs a (free, gated) Hugging Face token:
#
# ```python
# from pyannote.audio import Pipeline            # pip install pyannote.audio
# from google.colab import userdata              # Colab secret named HF_TOKEN
# pipe = Pipeline.from_pretrained("pyannote/speaker-diarization-community-1",
#                                 token=userdata.get("HF_TOKEN"))  # accept the model's conditions first
# diarization = pipe("meeting.wav")
# ```
#
# Then assign each ASR word to the speaker turn that overlaps its forced-aligned time span. Check the
# model card for the current pipeline name and the exact authentication argument.

# %% [markdown]
# ## Exercises
# See [Lecture 10 · Exercises](https://github.com/tuandung222/modern-asr-lectures-winter-2026/blob/main/course/10_long_form/README.md#9-exercises):
# overlap vs stitching errors, VAD parameter sweeps, aligning a whole clip, and timestamp error of
# Whisper segments against forced alignment.
