# colab: gpu
# %% [markdown]
# # Lecture 07 · Self-supervised speech representations: lab
# Two parts.
# **A. Look inside a pre-trained SSL encoder.** We run `facebook/wav2vec2-base` (pre-trained on
# 960 h of unlabeled LibriSpeech, no transcripts) on a few utterances, extract all hidden layers,
# and measure how similar the layers are to each other (linear CKA), how robust each layer is to
# added noise, and how much CTC fine-tuning on 960 h (`facebook/wav2vec2-base-960h`) changed
# each layer.
# **B. Fine-tune an SSL encoder with CTC on Vietnamese.** We build a Vietnamese *character*
# vocabulary that keeps every diacritic, stream ~160 FLEURS-vi train utterances, add a fresh CTC
# head to `facebook/wav2vec2-xls-r-300m` (multilingual pre-training) and train for a few hundred
# steps. The loss goes down; the transcripts will still be poor. That is expected: real recipes
# train for thousands of steps on tens of hours (see the lecture).
#
# GPU (Colab T4 is enough) runs the real lab in roughly 10 minutes. On CPU the notebook still runs
# end to end: it switches part B to `wav2vec2-base` and a handful of steps, which only proves the
# pipeline works.
#
# [Lecture text](https://github.com/tuandung222/modern-asr-lectures-winter-2026/blob/main/course/07_ssl/README.md)

# %% [markdown]
# ## 0. Setup

# %%
import importlib.util
import subprocess
import sys

# fmt: off
if importlib.util.find_spec("modern_asr") is None:  # Colab: install the course package (+ extras)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "modern-asr[hf] @ git+https://github.com/tuandung222/modern-asr-lectures-winter-2026"],
                   check=True)
# fmt: on

# %%
import dataclasses
import json
import random
import shutil
import tempfile
import time
import unicodedata
from pathlib import Path

import numpy as np
import torch
from transformers import (
    AutoFeatureExtractor,
    Wav2Vec2CTCTokenizer,
    Wav2Vec2ForCTC,
    Wav2Vec2Model,
    Wav2Vec2Processor,
)

from modern_asr.bench.runner import iter_dataset
from modern_asr.metrics import cer, wer
from modern_asr.registry import datasets, load_backend
from modern_asr.text import normalize_en, normalize_vi

device = "cuda" if torch.cuda.is_available() else "cpu"
ON_GPU = device == "cuda"
random.seed(0)
torch.manual_seed(0)
rng = np.random.default_rng(0)

PROBE_MODEL = "facebook/wav2vec2-base"  # SSL only (no CTC head), English LibriSpeech
FINETUNED_MODEL = "facebook/wav2vec2-base-960h"  # same encoder + CTC head, fine-tuned on 960 h
# Part B budget: GPU = the real lab, CPU = a smoke run that only proves the pipeline works.
FT_MODEL = "facebook/wav2vec2-xls-r-300m" if ON_GPU else "facebook/wav2vec2-base"
N_TRAIN = 160 if ON_GPU else 12  # FLEURS-vi train utterances
MAX_SECONDS = 12.0 if ON_GPU else 8.0  # skip longer utterances (memory)
STEPS = 300 if ON_GPU else 12
BATCH = 4 if ON_GPU else 2
N_TEST = 8 if ON_GPU else 3
OUT_DIR = Path("/content" if Path("/content").exists() else tempfile.mkdtemp()) / "w2v-vi-ctc"
print(f"device={device}  part B model={FT_MODEL}  train={N_TRAIN} utts  steps={STEPS}")
try:
    import matplotlib.pyplot as plt
except ImportError:  # plots are optional
    plt = None

# %% [markdown]
# ## Part A · 1. What comes out of an SSL encoder
# wav2vec 2.0 eats raw 16 kHz samples. A 7-layer CNN downsamples them by the product of its
# strides (320 samples = 20 ms per frame), then a Transformer contextualizes the frames. With
# `output_hidden_states=True` we get the CNN output after projection + positional convolution
# ("layer 0") and the output of every Transformer layer.

# %%
fe_probe = AutoFeatureExtractor.from_pretrained(PROBE_MODEL)
ssl = Wav2Vec2Model.from_pretrained(PROBE_MODEL).to(device).eval()
cfg = ssl.config
stride = int(np.prod(cfg.conv_stride))
print(
    f"CNN strides {cfg.conv_stride} -> {stride} samples = {1000 * stride / 16000:.0f} ms per frame"
)
print(f"Transformer: {cfg.num_hidden_layers} layers, width {cfg.hidden_size}")
print(f"parameters: {sum(p.numel() for p in ssl.parameters()) / 1e6:.0f} M")

en_utts = list(iter_dataset(datasets()["librispeech-test-clean"], limit=6))
print(f"{len(en_utts)} LibriSpeech utterances, {sum(u.audio.size for u in en_utts) / 16000:.0f} s")


@torch.no_grad()
def layer_states(model, fe, audio: np.ndarray) -> list[torch.Tensor]:
    """All hidden states of one utterance: list over layers of (frames, width), float32 on CPU."""
    inputs = fe(audio, sampling_rate=16_000, return_tensors="pt")
    out = model(inputs.input_values.to(device), output_hidden_states=True)
    return [h[0].float().cpu() for h in out.hidden_states]


states = [layer_states(ssl, fe_probe, u.audio) for u in en_utts]
n_layers = len(states[0])
print(f"{n_layers} hidden states per utterance; first utterance: {tuple(states[0][0].shape)}")
print(f"frames per second: {states[0][0].shape[0] / (en_utts[0].audio.size / 16000):.1f}")

# %% [markdown]
# **What to notice:** ~50 frames per second, each a 768-d vector. Every layer has the same shape,
# so we can compare layers directly.

# %% [markdown]
# ## Part A · 2. Layer-to-layer similarity (linear CKA)
# Centered Kernel Alignment (Kornblith et al., 2019) compares two sets of representations of the
# *same* frames, invariant to rotations and scaling:
# $\mathrm{CKA}(X, Y) = \lVert Y^\top X \rVert_F^2 / (\lVert X^\top X \rVert_F\, \lVert Y^\top Y \rVert_F)$
# with column-centered X, Y (frames × features). 1 = same information up to a linear map.


# %%
def linear_cka(x: torch.Tensor, y: torch.Tensor) -> float:
    x = (x - x.mean(0)).double()
    y = (y - y.mean(0)).double()
    num = (y.T @ x).norm() ** 2
    return float(num / ((x.T @ x).norm() * (y.T @ y).norm()))


def stack(states_list, layer: int, max_frames: int = 3000) -> torch.Tensor:
    x = torch.cat([s[layer] for s in states_list])
    return x[:max_frames]


cka = np.array(
    [
        [linear_cka(stack(states, i), stack(states, j)) for j in range(n_layers)]
        for i in range(n_layers)
    ]
)
print("CKA with layer 0 :", np.round(cka[0], 2))
print("CKA with the last:", np.round(cka[-1], 2))
if plt is not None:
    plt.figure(figsize=(4.5, 3.8))
    plt.imshow(cka, vmin=0, vmax=1, cmap="magma")
    plt.colorbar(label="linear CKA")
    plt.xlabel("layer")
    plt.ylabel("layer")
    plt.title(f"{PROBE_MODEL.split('/')[1]}: layer similarity")
    plt.tight_layout()
    plt.show()

# %% [markdown]
# **What to notice:** neighbouring layers are very similar (bright band along the diagonal) and
# similarity decays with distance. Look at the *last* layers of the pre-trained model: they are
# trained to solve the pre-training task (pick the right quantized target among distractors) and
# often look different from the middle layers. Layer-wise analyses (Pasad et al., 2021) found that
# word- and phone-level information peaks in the middle layers of pre-trained wav2vec 2.0, which
# is why feature-extraction benchmarks such as SUPERB learn a weighted sum over all layers.

# %% [markdown]
# ## Part A · 3. Which layers are robust to noise?
# Add white noise at 10 dB SNR and compare each layer's frames on clean vs noisy input (cosine
# similarity, averaged over frames). The CNN sees the noise directly; deeper layers can learn to
# ignore some of it.


# %%
def add_noise(x: np.ndarray, snr_db: float) -> np.ndarray:
    noise = rng.standard_normal(x.size).astype(np.float32)
    scale = np.sqrt((x**2).mean() / (10 ** (snr_db / 10) * (noise**2).mean()))
    return (x + scale * noise).astype(np.float32)


def mean_cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.nn.functional.cosine_similarity(a, b, dim=-1).mean())


noisy_states = [layer_states(ssl, fe_probe, add_noise(u.audio, 10.0)) for u in en_utts]
robust = [
    np.mean([mean_cos(c[layer], n[layer]) for c, n in zip(states, noisy_states, strict=True)])
    for layer in range(n_layers)
]
print("clean vs noisy cosine per layer:", np.round(robust, 3))

# %% [markdown]
# ## Part A · 4. What did CTC fine-tuning change?
# `wav2vec2-base-960h` started from the same checkpoint and was fine-tuned with a character CTC
# head on 960 h of transcribed LibriSpeech. Compare the two models layer by layer on the same
# frames, then check that the fine-tuned one really transcribes.

# %%
proc_ft = Wav2Vec2Processor.from_pretrained(FINETUNED_MODEL)
ft = Wav2Vec2ForCTC.from_pretrained(FINETUNED_MODEL).to(device).eval()
ft_states = [layer_states(ft, proc_ft.feature_extractor, u.audio) for u in en_utts]
same_layer = [linear_cka(stack(states, i), stack(ft_states, i)) for i in range(n_layers)]
print("CKA(pre-trained layer i, fine-tuned layer i):", np.round(same_layer, 2))

with torch.no_grad():
    hyps = []
    for u in en_utts:
        inputs = proc_ft.feature_extractor(u.audio, sampling_rate=16_000, return_tensors="pt")
        logits = ft(inputs.input_values.to(device)).logits
        hyps.append(proc_ft.batch_decode(logits.argmax(-1))[0])
print(
    f"wav2vec2-base-960h greedy CTC: WER {wer([u.text for u in en_utts], hyps, normalize_en):.1%}"
)
print("  ref:", en_utts[0].text[:90])
print("  hyp:", hyps[0][:90])

if plt is not None:
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(robust, "o-", label="clean vs noisy (cosine), pre-trained")
    ax.plot(same_layer, "s-", label="pre-trained vs fine-tuned (CKA)")
    ax.set_xlabel("layer")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.show()

# %% [markdown]
# **What to notice**
# - Pre-trained vs fine-tuned similarity is typically high in the lower layers and drops in the top
#   layers: fine-tuning mostly rewrites the top of the network (also reported by Pasad et al.,
#   2021). That is why recipes freeze the CNN, and why a few hours of labels can be enough.
# - Read the noise curve together with the first plot: robustness differs by depth, so the best
#   layer for a downstream task depends on the task and the acoustic conditions.
# - Six utterances is a tiny sample; treat the curves as qualitative.

# %%
del ssl, ft, states, noisy_states, ft_states  # free memory before part B
if ON_GPU:
    torch.cuda.empty_cache()

# %% [markdown]
# ## Part B · 1. A Vietnamese character vocabulary
# For CTC on Vietnamese we predict characters, and the diacritics *are* the characters: `a à á ả
# ã ạ ă ằ ...` are distinct symbols. Rather than collecting characters from a small training set
# (and missing rare ones), we generate the full set: 12 vowel letters × 6 tones (in NFC, i.e. one
# code point each), the consonants incl. `đ`, the foreign letters `f j w z`, digits and `'`. `|`
# is the word delimiter that the tokenizer uses for spaces.

# %%
TONE_MARKS = ["", "\u0300", "\u0301", "\u0309", "\u0303", "\u0323"]  # ngang huyền sắc hỏi ngã nặng
VOWELS = "aăâeêioôơuưy"
vowels = [unicodedata.normalize("NFC", v + t) for v in VOWELS for t in TONE_MARKS]
assert all(len(v) == 1 for v in vowels)
chars = sorted(set(vowels) | set("bcdđghklmnpqrstvx") | set("fjwz") | set("0123456789'"))
vocab = {"<pad>": 0, "<unk>": 1, "|": 2} | {c: i + 3 for i, c in enumerate(chars)}
print(f"{len(vocab)} symbols:", "".join(chars))

tmp_tok = Path(tempfile.mkdtemp())
(tmp_tok / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
tokenizer = Wav2Vec2CTCTokenizer(
    str(tmp_tok / "vocab.json"),
    unk_token="<unk>",
    pad_token="<pad>",
    word_delimiter_token="|",
    bos_token=None,  # CTC needs no BOS/EOS; leaving the defaults would add 2 unused ids
    eos_token=None,
)
feature_extractor = AutoFeatureExtractor.from_pretrained(FT_MODEL)
processor = Wav2Vec2Processor(feature_extractor=feature_extractor, tokenizer=tokenizer)
example = normalize_vi("Hà Nội là thủ đô của Việt Nam.")
ids = tokenizer(example).input_ids
print(example, "->", ids[:12], "...", "->", tokenizer.decode(ids, group_tokens=False))

# %% [markdown]
# ## Part B · 2. Data: FLEURS-vi train, streamed
# The registry ships only evaluation splits; for training we copy the `fleurs-vi` spec and change
# the split (FLEURS separates train and test by *sentence*). Labels go through the same
# `normalize_vi` we score with: lowercase, NFC, no punctuation, one tone-placement style.

# %%
vi_test_spec = datasets()["fleurs-vi"]
vi_train_spec = dataclasses.replace(vi_test_spec, key="fleurs-vi-train", split="train")

t0 = time.perf_counter()
train = []
for u in iter_dataset(vi_train_spec, limit=N_TRAIN * 3):
    if u.audio.size <= MAX_SECONDS * 16_000:
        train.append((u.audio, normalize_vi(u.text)))
    if len(train) == N_TRAIN:
        break
test = [(u.audio, normalize_vi(u.text)) for u in iter_dataset(vi_test_spec, limit=N_TEST)]
hours = sum(a.size for a, _ in train) / 16_000 / 3600
print(
    f"train: {len(train)} utts = {hours * 60:.1f} min   test: {len(test)} utts   ({time.perf_counter() - t0:.0f} s)"
)
oov = sum(c not in vocab for _, t in train for c in t.replace(" ", ""))
print(f"characters outside the vocabulary in train labels: {oov}")
print("example label:", train[0][1][:100])

# %% [markdown]
# ## Part B · 3. Model: pre-trained encoder + fresh CTC head
# `Wav2Vec2ForCTC.from_pretrained` loads the SSL encoder and adds a randomly initialized linear
# layer of size `vocab_size`. Settings that matter for a short run:
# - `freeze_feature_encoder()`: the CNN is not updated (standard in every wav2vec 2.0 recipe);
# - `ctc_zero_infinity=True`: utterances whose label is too long for the frames don't blow up;
# - `layerdrop=0.0`, small `mask_time_prob`: less regularization, since we train so briefly;
# - the head gets a larger learning rate than the pre-trained encoder.

# %%
model = Wav2Vec2ForCTC.from_pretrained(
    FT_MODEL,
    vocab_size=len(tokenizer),
    pad_token_id=tokenizer.pad_token_id,
    ctc_loss_reduction="mean",
    ctc_zero_infinity=True,
    layerdrop=0.0,
    mask_time_prob=0.05,
).to(device)
model.freeze_feature_encoder()
n_train_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(
    f"{FT_MODEL}: {sum(p.numel() for p in model.parameters()) / 1e6:.0f} M params, {n_train_params / 1e6:.0f} M trainable"
)

head = list(model.lm_head.parameters())
body = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("lm_head")]
opt = torch.optim.AdamW(
    [{"params": body, "lr": 1e-4}, {"params": head, "lr": 1e-3}], weight_decay=0.0
)
warmup = max(1, STEPS // 10)
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: min(1.0, (s + 1) / warmup) * max(0.0, (STEPS - s) / max(1, STEPS - warmup))
)
use_bf16 = ON_GPU and torch.cuda.is_bf16_supported()
amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
scaler = torch.amp.GradScaler("cuda", enabled=ON_GPU and not use_bf16)
print(f"mixed precision: {amp_dtype if ON_GPU else 'off (CPU)'}")


def collate(items):
    audio = [a for a, _ in items]
    batch = feature_extractor(audio, sampling_rate=16_000, return_tensors="pt", padding=True)
    labels = tokenizer([t for _, t in items], padding=True, return_tensors="pt")
    batch["labels"] = labels.input_ids.masked_fill(labels.attention_mask.ne(1), -100)
    return batch.to(device)


# %% [markdown]
# ## Part B · 4. Train
# A plain PyTorch loop: random mini-batches, mixed precision on GPU, gradient clipping.

# %%
model.train()
losses, t0 = [], time.perf_counter()
order: list[int] = []
for step in range(1, STEPS + 1):
    if len(order) < BATCH:
        order = random.sample(range(len(train)), len(train))
    batch = collate([train[order.pop()] for _ in range(BATCH)])
    with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=ON_GPU):
        loss = model(**batch).loss
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(opt)
    scaler.update()
    sched.step()
    losses.append(loss.item())
    if step % max(1, STEPS // 12) == 0 or step == 1:
        print(
            f"step {step:4d}  ctc_loss {np.mean(losses[-10:]):.3f}  ({time.perf_counter() - t0:.0f} s)"
        )
print(f"trained {STEPS} steps in {time.perf_counter() - t0:.0f} s")

if plt is not None:
    plt.figure(figsize=(6, 3))
    plt.plot(losses, alpha=0.4, label="per step")
    k = max(1, len(losses) // 20)
    plt.plot(np.convolve(losses, np.ones(k) / k, mode="valid"), label=f"moving avg ({k})")
    plt.xlabel("step")
    plt.ylabel("CTC loss")
    plt.yscale("log")
    plt.legend()
    plt.tight_layout()
    plt.show()

# %% [markdown]
# **What to notice:** the loss falls fast at first (the head learns to predict mostly blank, the
# easiest way to lower CTC loss) and then flattens. In longer runs there is usually a second drop
# when the model starts emitting characters in the right places; with a few hundred steps on a
# few minutes of audio you may or may not reach it.

# %% [markdown]
# ## Part B · 5. Decode
# Greedy CTC decoding: argmax per frame, collapse repeats, drop blanks (`<pad>` is the blank here),
# map `|` back to spaces. `Wav2Vec2CTCTokenizer.batch_decode` does exactly that.


# %%
@torch.no_grad()
def transcribe(items):
    model.eval()
    hyps = []
    for audio, _ in items:
        inputs = feature_extractor(audio, sampling_rate=16_000, return_tensors="pt").to(device)
        with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=ON_GPU):
            logits = model(**inputs).logits
        hyps.append(tokenizer.batch_decode(logits.argmax(-1))[0])
    return hyps


for name, items in [("train (seen)", train[:N_TEST]), ("test (unseen)", test)]:
    hyps = transcribe(items)
    refs = [t for _, t in items]
    print(
        f"{name:14} CER {cer(refs, hyps, normalize_vi):6.1%}   WER {wer(refs, hyps, normalize_vi):6.1%}"
    )
    for ref, hyp in list(zip(refs, hyps, strict=True))[:2]:
        print(f"   ref: {ref[:80]}")
        print(f"   hyp: {hyp[:80] or '(empty: all blank)'}")

# %% [markdown]
# **What to notice:** an empty or garbled output after a few minutes of training is the normal
# state of a CTC fine-tune that has not yet "taken off"; WER near or above 100% here says nothing
# about the method. To get a usable Vietnamese model you need roughly: thousands of steps, tens of
# hours of labeled audio, a tuned learning-rate schedule, and evaluation on held-out speakers
# (lecture §6 and lecture 12). Compare the seen and unseen rows: if the train CER drops far below
# the test CER, the model is memorizing the few utterances it saw.

# %% [markdown]
# ## Part B · 6. Plug it into the course tooling
# A saved checkpoint + processor directory is a valid `hf:` model reference for `load_backend`, so
# `masr bench` can score it like any other model:
# ```bash
# masr bench -m hf:/content/w2v-vi-ctc -d fleurs-vi --limit 200
# ```

# %%
try:
    model.save_pretrained(OUT_DIR)
    processor.save_pretrained(OUT_DIR)
    asr = load_backend(f"hf:{OUT_DIR}")
    out = asr.transcribe(test[0][0], language="vi")
    print(f"load_backend('hf:{OUT_DIR}') -> {out.text[:80]!r}  (RTFx {out.rtfx:.0f})")
    del asr
except Exception as e:  # keep the notebook going; the point of the cell is the interface
    print(f"could not round-trip through load_backend: {type(e).__name__}: {e}")
finally:
    if not Path("/content").exists():
        shutil.rmtree(OUT_DIR.parent, ignore_errors=True)  # temp dir outside Colab: clean up
shutil.rmtree(tmp_tok, ignore_errors=True)

# %% [markdown]
# ## Exercises
# See the [lecture](https://github.com/tuandung222/modern-asr-lectures-winter-2026/blob/main/course/07_ssl/README.md#exercises):
# train longer and find the "take-off" step, compare XLS-R with `wav2vec2-base` (English-only
# pre-training) on Vietnamese, try a syllable vocabulary, add an n-gram LM from lecture 06.
