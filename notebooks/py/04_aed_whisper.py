# colab: gpu
# %% [markdown]
# # Lecture 04 · Attention encoder-decoder & Whisper: lab
#
# Take Whisper apart with `transformers` (`WhisperProcessor`, `WhisperForConditionalGeneration`):
# shapes and sizes, the special-token format, language identification, greedy vs beam search,
# timestamps, prompting, sequential vs chunked long-form decoding, hallucinations on silence and
# noise (and an energy-VAD gate against them), and finally whisper-tiny vs large-v3-turbo vs
# PhoWhisper-small on 20 Vietnamese FLEURS utterances.
#
# Runtime: a GPU runtime (free T4 is enough) takes a few minutes. On CPU the notebook still runs
# top to bottom with whisper-tiny only. Downloads: whisper-tiny (~150 MB); on GPU also
# whisper-large-v3-turbo (~1.6 GB) and the gated `vinai/PhoWhisper-small` (~1 GB, skipped without a
# Hugging Face token). Audio is streamed from the Hub (8 LibriSpeech + 20 FLEURS-vi utterances).
#
# [Lecture text](https://github.com/tuandung222/modern-asr-lectures-winter-2026/blob/main/course/04_aed_whisper/README.md)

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
import gc
import os
import tempfile
import time
from pathlib import Path

import matplotlib

if (
    "IPython" not in sys.modules
):  # plain `python notebooks/py/04_aed_whisper.py`: never open windows
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import transformers
from transformers import AutoConfig, WhisperForConditionalGeneration, WhisperProcessor

from modern_asr.bench.runner import iter_dataset
from modern_asr.metrics import cer, wer
from modern_asr.registry import datasets, load_backend
from modern_asr.streaming import EnergyVAD
from modern_asr.text import normalize

device = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if device == "cuda" else torch.float32
SR = 16_000
OUT = (
    Path("/content/lecture04")
    if Path("/content").exists()
    else Path(tempfile.gettempdir()) / "lecture04"
)
OUT.mkdir(parents=True, exist_ok=True)
print("torch", torch.__version__, "| transformers", transformers.__version__, "| device", device)

# Optional: a Hugging Face token unlocks the gated PhoWhisper checkpoint in section 8.
# On Colab, add a secret named HF_TOKEN (key icon in the left bar) after accepting the model terms
# at https://huggingface.co/vinai/PhoWhisper-small. Everything else works without it.
if not os.environ.get("HF_TOKEN"):
    try:
        from google.colab import userdata  # type: ignore

        os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
    except Exception:
        pass
print("HF token available:", bool(os.environ.get("HF_TOKEN")))


def show(fig, name):
    """Save every figure; display it only inside Jupyter/Colab."""
    path = OUT / f"{name}.png"
    fig.savefig(path, dpi=110, bbox_inches="tight")
    if "IPython" in sys.modules:
        plt.show()
    else:
        print(f"(saved {path})")
    plt.close(fig)


def free_memory():
    """Call after dropping your references (x = None) to release RAM / GPU memory."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# %% [markdown]
# ### Data: a few short utterances, streamed
#
# `iter_dataset` streams rows from the Hub and decodes audio to 16 kHz float32. We keep clips
# ≤ 28 s so every clip fits in one Whisper window (long-form gets its own section).


# %%
def take(key, n, max_s=28.0, scan=60):
    out = []
    for u in iter_dataset(datasets()[key], limit=scan):
        if u.audio.size / SR <= max_s:
            out.append(u)
        if len(out) == n:
            break
    return out


t0 = time.perf_counter()
en_utts = take("librispeech-test-clean", 8)
vi_utts = take("fleurs-vi", 20)
print(
    f"loaded {len(en_utts)} EN + {len(vi_utts)} VI utterances in {time.perf_counter() - t0:.0f} s"
)
print(f"EN durations (s): {[round(u.audio.size / SR, 1) for u in en_utts]}")
print(f"VI durations (s): {[round(u.audio.size / SR, 1) for u in vi_utts]}")
print("VI example reference:", vi_utts[0].text)

# %% [markdown]
# ## 1. Anatomy of a Whisper model
#
# We use whisper-tiny for the mechanics (fast everywhere). The processor bundles the feature
# extractor (log-mels, Lecture 01) and the tokenizer.

# %%
TINY = "openai/whisper-tiny"
processor = WhisperProcessor.from_pretrained(TINY)
model = WhisperForConditionalGeneration.from_pretrained(TINY, dtype=DTYPE).to(device).eval()
fe, tok = processor.feature_extractor, processor.tokenizer


def features(audio, fe=fe, model=model):
    """16 kHz float32 waveform -> (1, n_mels, 3000) log-mel, padded/truncated to 30 s."""
    x = fe(audio, sampling_rate=SR, return_tensors="pt").input_features
    return x.to(model.device, model.dtype)


x = features(en_utts[0].audio)
with torch.no_grad():
    enc = model.model.encoder(x).last_hidden_state
print(
    f"audio {en_utts[0].audio.size / SR:.1f} s -> input_features {tuple(x.shape)} -> encoder output {tuple(enc.shape)}"
)
n_enc = sum(p.numel() for p in model.model.encoder.parameters())
n_dec = sum(p.numel() for p in model.model.decoder.parameters())
print(
    f"parameters: encoder {n_enc / 1e6:.1f}M, decoder {n_dec / 1e6:.1f}M (incl. token embeddings, "
    f"tied with the output layer), total {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M"
)

# %% [markdown]
# Compare checkpoints by their `config.json` only (a few kB each, no weights downloaded):

# %%
print(
    f"{'checkpoint':34s} {'enc':>4s} {'dec':>4s} {'d_model':>8s} {'heads':>6s} {'mels':>5s} {'vocab':>6s}"
)
for mid in (
    "openai/whisper-tiny",
    "openai/whisper-small",
    "openai/whisper-large-v3",
    "openai/whisper-large-v3-turbo",
):
    try:
        c = AutoConfig.from_pretrained(mid)
        print(
            f"{mid:34s} {c.encoder_layers:4d} {c.decoder_layers:4d} {c.d_model:8d} "
            f"{c.encoder_attention_heads:6d} {c.num_mel_bins:5d} {c.vocab_size:6d}"
        )
    except Exception as e:  # offline / Hub hiccup: not fatal
        print(f"{mid:34s} config unavailable ({type(e).__name__})")

# %% [markdown]
# **What to notice**
# - Whatever the clip length, the encoder sees 3000 mel frames (30 s, padded) and outputs 1500
#   positions of 20 ms: padding short clips wastes compute, which is what Moonshine-style
#   variable-length encoders avoid.
# - large-v3-turbo has the large-v3 encoder (32 layers, 128 mels) but only 4 decoder layers.

# %% [markdown]
# ## 2. The token format

# %%
vocab = tok.get_vocab()
specials = [
    "<|startoftranscript|>",
    "<|en|>",
    "<|vi|>",
    "<|transcribe|>",
    "<|translate|>",
    "<|notimestamps|>",
    "<|startofprev|>",
    "<|endoftext|>",
    "<|nospeech|>",
    "<|nocaptions|>",
    "<|0.00|>",
    "<|0.02|>",
    "<|30.00|>",
]
for s in specials:
    print(f"{s:24s} {vocab.get(s, '(not in this vocabulary)')}")

gcfg = model.generation_config
LANG_TO_ID = dict(getattr(gcfg, "lang_to_id", None) or {})
print(
    f"\nlanguages: {len(LANG_TO_ID)} | no_timestamps_token_id = {gcfg.no_timestamps_token_id} "
    f"-> first timestamp token id = {gcfg.no_timestamps_token_id + 1}"
)

with torch.no_grad():
    ids = model.generate(features(en_utts[0].audio), language="en", task="transcribe")
print("\ngenerated tokens:", tok.convert_ids_to_tokens(ids[0].tolist())[:24], "...")
print("decoded:", tok.decode(ids[0], skip_special_tokens=True).strip())
print("reference:", en_utts[0].text)

# %% [markdown]
# How many tokens does a word cost? Byte-level BPE trained mostly on English text splits
# Vietnamese syllables with tone marks into more pieces.


# %%
def tokens_per_word(texts):
    n_tok = sum(len(tok(t, add_special_tokens=False).input_ids) for t in texts)
    n_words = sum(len(t.split()) for t in texts)
    return n_tok / n_words


print(
    f"tokens per word: EN {tokens_per_word([u.text for u in en_utts]):.2f} | "
    f"VI {tokens_per_word([u.text for u in vi_utts]):.2f}"
)
print(
    "example:",
    tok.convert_ids_to_tokens(
        tok(
            vi_utts[0].text.split()[0] + " " + vi_utts[0].text.split()[1], add_special_tokens=False
        ).input_ids
    ),
)

# %% [markdown]
# **What to notice**: the output begins with the decoder prompt
# `<|startoftranscript|><|en|><|transcribe|><|notimestamps|>`; everything Whisper "knows" about the
# task is in those tokens. Byte-level tokens print as odd characters (`Ġ` = leading space,
# Vietnamese letters as byte fragments): that is expected.

# %% [markdown]
# ## 3. Language identification
#
# Feed only `<|startoftranscript|>`, read the next-token logits, keep language tokens, softmax.

# %%
SOT = vocab["<|startoftranscript|>"]
lang_tokens = list(LANG_TO_ID)
lang_ids = torch.tensor(list(LANG_TO_ID.values()), device=device)


def lang_probs(audio, top=5):
    with torch.no_grad():
        logits = (
            model(
                input_features=features(audio),
                decoder_input_ids=torch.tensor([[SOT]], device=device),
            )
            .logits[0, -1]
            .float()
        )
    p = logits[lang_ids].softmax(-1)
    best = p.topk(top)
    return [(lang_tokens[int(i)], float(v)) for v, i in zip(best.values, best.indices, strict=True)]


fig, axes = plt.subplots(1, 2, figsize=(10, 3))
for ax, (name, utt) in zip(
    axes, [("English clip", en_utts[0]), ("Vietnamese clip", vi_utts[0])], strict=True
):
    top = lang_probs(utt.audio)
    print(name, [(t, round(p, 3)) for t, p in top])
    ax.bar([t.strip("<|>") for t, _ in top], [p for _, p in top])
    ax.set(title=f"{name}: p(language)", ylim=(0, 1))
show(fig, "language_id")

# the library helper does the same arg-max (returns token ids)
try:
    det = model.detect_language(features(vi_utts[0].audio))
    print("model.detect_language ->", tok.convert_ids_to_tokens(det.flatten().tolist()))
except Exception as e:
    print("detect_language not available in this transformers version:", type(e).__name__, e)

# short clips are harder: crop the Vietnamese clip
for secs in (0.5, 1, 2, 5):
    p_vi = dict(lang_probs(vi_utts[0].audio[: int(secs * SR)], top=len(lang_tokens))).get(
        "<|vi|>", 0.0
    )
    print(f"first {secs:>3} s of the VI clip: p(<|vi|>) = {p_vi:.3f}")

# %% [markdown]
# **What to notice**: on full clips language ID is usually confident; on very short crops it gets
# unsure. In production, **force the language** when you know it.

# %% [markdown]
# ## 4. Greedy vs beam search


# %%
def transcribe(audio, language, mdl=model, prompt_ids=None, **gen):
    x = fe(audio, sampling_rate=SR, return_tensors="pt").input_features.to(mdl.device, mdl.dtype)
    kw = dict(language=language, task="transcribe", **gen)
    if prompt_ids is not None:
        kw["prompt_ids"] = prompt_ids
    with torch.no_grad():
        ids = mdl.generate(x, **kw)
    return tok.decode(ids[0], skip_special_tokens=True).strip()


def norm_en(s):
    return normalize(s, "en")


refs_en = [u.text for u in en_utts]
for label, gen in [("greedy", {}), ("beam=5", {"num_beams": 5})]:
    t0 = time.perf_counter()
    hyps = [transcribe(u.audio, "en", **gen) for u in en_utts]
    dt = time.perf_counter() - t0
    print(f"{label:7s} WER {wer(refs_en, hyps, norm_en):6.2%}  time {dt:5.1f} s")
print("\nexample hyp:", hyps[0])

# %% [markdown]
# **What to notice**: beam search costs several times more decoder work for a usually small WER
# gain on clean speech; it matters more on hard audio and in long-form decoding, where it also
# reduces degenerate outputs. Results vary with model size and data.

# %% [markdown]
# ## 5. Timestamps and prompting

# %%
utt = en_utts[1]
with torch.no_grad():
    ids = model.generate(
        features(utt.audio), language="en", task="transcribe", return_timestamps=True
    )
print("with timestamp tokens:\n ", tok.decode(ids[0], decode_with_timestamps=True))
try:
    offs = tok.decode(ids[0], output_offsets=True)["offsets"]
    for o in offs:
        print(f"  [{o['timestamp'][0]:6.2f} → {o['timestamp'][1]:6.2f}] {o['text'].strip()}")
except Exception as e:
    print("offsets unavailable:", type(e).__name__, e)

# %% [markdown]
# Prompting: `get_prompt_ids` builds `<|startofprev|> text`. We try three prompts on each English
# clip: none, an "oracle glossary" of the reference's longest words (an upper bound on what a
# good domain glossary could do), and an unrelated prompt.


# %%
def strip_prompt(text, prompt):
    t, p = text.strip(), prompt.strip()
    return t[len(p) :].strip() if p and t.startswith(p) else t  # some versions echo the prompt


rows = {"no prompt": [], "oracle glossary": [], "unrelated prompt": []}
for u in en_utts:
    words = sorted(set(norm_en(u.text).split()), key=len, reverse=True)[:4]
    prompts = {
        "oracle glossary": ", ".join(w.capitalize() for w in words) + ".",
        "unrelated prompt": "Quarterly earnings call: EBITDA, guidance, buybacks.",
    }
    rows["no prompt"].append(transcribe(u.audio, "en"))
    for name, p in prompts.items():
        pids = tok.get_prompt_ids(p, return_tensors="pt").to(device)
        rows[name].append(strip_prompt(transcribe(u.audio, "en", prompt_ids=pids), p))
for name, hyps in rows.items():
    print(f"{name:17s} WER {wer(refs_en, hyps, norm_en):6.2%}")

# %% [markdown]
# **What to notice**
# - Timestamps are quantized to 20 ms tokens; segment boundaries usually fall at pauses.
# - A glossary prompt can fix rare words, an unrelated prompt can hurt. Small models are more
#   sensitive to prompts; with 8 utterances the differences are noisy (results vary).

# %% [markdown]
# ## 6. Long-form: sequential vs chunked
#
# Concatenate FLEURS-vi utterances (0.5 s gaps) into ~1 minute of audio. The course's `hf` backend
# does *sequential* long-form when no `chunk_length_s` is given (the pipeline passes untruncated
# features to `generate`, which slides on timestamps) and *chunked* batched long-form with
# `chunk_length_s=30`. On GPU we use large-v3-turbo, on CPU whisper-tiny.

# %%
LONG_ID = "openai/whisper-large-v3-turbo" if device == "cuda" else TINY
gap = np.zeros(SR // 2, dtype=np.float32)
pieces, refs_long = [], []
for u in vi_utts:
    pieces += [u.audio, gap]
    refs_long.append(u.text)
    if sum(p.size for p in pieces) / SR >= 60:
        break
long_audio = np.concatenate(pieces)
long_ref = " ".join(refs_long)
print(
    f"long-form test audio: {long_audio.size / SR:.1f} s from {len(refs_long)} utterances; model {LONG_ID}"
)


def norm_vi(s):
    return normalize(s, "vi")


for mode, opts in [("sequential", {}), ("chunked (30 s)", {"chunk_length_s": 30})]:
    backend = None
    try:
        backend = load_backend(f"hf:{LONG_ID}", **opts)
        backend.transcribe(np.zeros(SR, dtype=np.float32), language="vi")  # warm-up (CUDA init)
        out = backend.transcribe(long_audio, language="vi")
        print(
            f"{mode:15s} WER {wer(long_ref, out.text, norm_vi):6.2%}  CER {cer(long_ref, out.text, norm_vi):6.2%}  "
            f"compute {out.compute_seconds:5.1f} s  RTFx {out.rtfx:6.1f}  segments {len(out.segments)}"
        )
        print("   ", out.text[:160], "...")
    except Exception as e:
        print(f"{mode}: failed ({type(e).__name__}: {e})")
    finally:
        backend = None
        free_memory()

# %% [markdown]
# **What to notice**: on a single minute of audio the two modes are close in quality; chunked wins
# on wall time when many chunks fit in one GPU batch (long files), sequential keeps cross-window
# context and cleaner boundaries. Exact numbers vary by GPU and model.

# %% [markdown]
# ## 7. Hallucinations on silence and noise
#
# Four inputs: digital silence, quiet hiss (−60 dBFS), loud white noise (−20 dBFS), and real
# speech. For each we report the fraction of 30 ms frames the energy VAD calls speech, Whisper's
# own no-speech probability, and the transcript (a) ungated, (b) behind an energy gate.

# %%
rng = np.random.default_rng(0)
inputs = {
    "digital silence": np.zeros(10 * SR, dtype=np.float32),
    "quiet hiss -60 dBFS": rng.normal(0, 0.001, 10 * SR).astype(np.float32),
    "loud noise -20 dBFS": rng.normal(0, 0.1, 10 * SR).astype(np.float32),
    "speech": en_utts[0].audio,
}
vad = EnergyVAD()  # 30 ms frames, threshold -40 dBFS
NOSPEECH = next((t for t in ("<|nospeech|>", "<|nocaptions|>") if t in vocab), None)


def speech_fraction(audio):
    frames = vad.speech_frames(audio)
    return float(frames.mean()) if frames.size else 0.0


def no_speech_prob(audio):
    if NOSPEECH is None:
        return float("nan")
    with torch.no_grad():
        logits = (
            model(
                input_features=features(audio),
                decoder_input_ids=torch.tensor([[SOT]], device=device),
            )
            .logits[0, -1]
            .float()
        )
    return float(logits.softmax(-1)[vocab[NOSPEECH]])


def gated_transcribe(audio, language, min_speech=0.05):
    if speech_fraction(audio) < min_speech:
        return "<skipped by VAD gate>"
    return transcribe(audio, language, max_new_tokens=MAX_NEW)


MAX_NEW = 128  # cap runaway repetition loops so the demo stays fast
for name, audio in inputs.items():
    print(
        f"--- {name}: speech frames {speech_fraction(audio):5.1%} | p({NOSPEECH}) {no_speech_prob(audio):.2f}"
    )
    for lang in ("en", "vi"):
        print(f"   [{lang}] ungated: {transcribe(audio, lang, max_new_tokens=MAX_NEW)[:90]!r}")
    print(f"   [en] gated  : {gated_transcribe(audio, 'en')[:90]!r}")

# %% [markdown]
# Whisper's own heuristics, as exposed by `transformers.generate` (no-speech skip, temperature
# fallback on low log-probability or high compression ratio). The thresholds are the defaults of the
# reference implementation. If your `transformers` version handles them differently for short
# audio, the cell prints the error instead of failing.

# %%
heuristics = {
    "no_speech_threshold": 0.6,
    "logprob_threshold": -1.0,
    "compression_ratio_threshold": 2.4,
    "temperature": (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
    "return_timestamps": True,
    "max_new_tokens": MAX_NEW,
}
for name, audio in inputs.items():
    try:
        print(f"{name:20s} -> {transcribe(audio, 'en', **heuristics)[:90]!r}")
    except Exception as e:
        print(f"{name:20s} -> heuristics failed: {type(e).__name__}: {str(e)[:120]}")

# %% [markdown]
# **What to notice**
# - Results vary by model and version. In our CPU test run (whisper-tiny, transformers 5.27),
#   digital silence came out as "you" in English and as a fluent Vietnamese question when `vi` was
#   forced; quiet hiss with `vi` produced a repetition loop; with Whisper's heuristics, hiss still
#   became "Thank you." (the no-speech skip also requires a low average log-probability, which a
#   confident hallucination does not have).
# - The energy gate removes silence and quiet hiss cheaply, but passes loud noise: energy is not
#   speech. The no-speech probability (high for silence, lower for noise) is a second, model-based
#   signal; a neural VAD is the robust fix.
# - Forcing the wrong language on real speech (the `[vi]` line for the English clip) is its own
#   failure mode: the decoder mixes languages and loops.

# %% [markdown]
# ## 8. Vietnamese: whisper-tiny vs large-v3-turbo vs PhoWhisper-small
#
# Same 20 FLEURS-vi utterances, same normalization (`normalize(text, "vi")`: lowercase, no
# punctuation, NFC, one tone-placement style), through the course's `load_backend`. The two large
# models run only on a GPU runtime. `vinai/PhoWhisper-small` is gated: without an accepted licence
# and token it is skipped with a message.

# %%
candidates = [("whisper-tiny", "whisper-tiny")]
if device == "cuda":
    candidates += [
        ("whisper-large-v3-turbo", "whisper-large-v3-turbo"),
        ("PhoWhisper-small", "hf:vinai/PhoWhisper-small"),
    ]
else:
    print("CPU runtime: only whisper-tiny (switch to a GPU runtime for turbo and PhoWhisper-small)")

refs_vi = [u.text for u in vi_utts]
results = {}
for name, ref in candidates:
    backend = None
    try:
        backend = load_backend(ref)
        lang = "vi"
        try:  # some fine-tuned checkpoints ship a generation config without language tokens
            backend.transcribe(np.zeros(SR, dtype=np.float32), language=lang)
        except Exception as e:
            print(f"{name}: language='vi' not accepted ({type(e).__name__}); decoding without it")
            lang = None
            backend.transcribe(np.zeros(SR, dtype=np.float32), language=lang)
        hyps, audio_s, compute_s = [], 0.0, 0.0
        for u in vi_utts:
            t = backend.transcribe(u.audio, language=lang)
            hyps.append(t.text)
            audio_s += t.audio_seconds
            compute_s += t.compute_seconds
        results[name] = {
            "wer": wer(refs_vi, hyps, norm_vi),
            "cer": cer(refs_vi, hyps, norm_vi),
            "rtfx": audio_s / compute_s,
            "hyps": hyps,
        }
        print(
            f"{name:24s} WER {results[name]['wer']:6.2%}  CER {results[name]['cer']:6.2%}  RTFx {results[name]['rtfx']:7.1f}"
        )
    except Exception as e:
        print(f"{name}: skipped ({type(e).__name__}: {str(e)[:200]})")
    finally:
        backend = None
        free_memory()

print(f"\n{'reference':24s}:", refs_vi[0])
for name, r in results.items():
    print(f"{name:24s}:", r["hyps"][0])

if results:
    fig, ax = plt.subplots(figsize=(6, 3))
    names = list(results)
    ax.bar(names, [results[n]["wer"] * 100 for n in names])
    ax.set(ylabel="WER (%)", title=f"FLEURS-vi, {len(refs_vi)} utterances (normalized)")
    show(fig, "vi_comparison")

# %% [markdown]
# **What to notice**
# - whisper-tiny is far from usable on Vietnamese (this repo measured 72% WER on 20 FLEURS-vi
#   utterances on CPU); model size matters enormously for lower-resource languages.
# - 20 utterances is a smoke test, not a benchmark: use `masr bench --limit 200` or more before
#   drawing conclusions (Lecture 11), and compare models on the *same* normalized references.
# - RTFx here includes Python and pipeline overhead at batch size 1; it is a relative, not
#   absolute, speed measure.

# %% [markdown]
# ## Exercises
#
# See [Lecture 04, section 10](https://github.com/tuandung222/modern-asr-lectures-winter-2026/blob/main/course/04_aed_whisper/README.md#10-exercises).
# Quick extensions of this notebook:
# 1. Section 7 with `language="vi"` and the gate threshold `min_speech` swept from 1% to 30%.
# 2. Section 5 with Vietnamese place names from the FLEURS references as prompts.
# 3. Section 6 on a 20-minute recording (e.g. a podcast you own), with VAD-first segmentation.
