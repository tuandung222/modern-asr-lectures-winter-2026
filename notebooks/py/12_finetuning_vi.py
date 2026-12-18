# colab: gpu
# %% [markdown]
# # Lecture 12 · Fine-tuning for Vietnamese: lab
# We adapt a small multilingual Whisper to Vietnamese with **LoRA** (PEFT) and a plain PyTorch
# training loop. The data is a few hundred FLEURS-vi *train* utterances streamed from the Hub, the
# labels go through the same `normalize_vi` we score with, and we measure WER on FLEURS-vi *test*
# before and after, plus a small English slice to see whether the model forgets. At the end we save
# the adapter (a few MB) and load it back onto a fresh base model.
#
# On a GPU (Colab T4 is enough) this uses `whisper-base` and a few hundred utterances; on CPU it
# falls back to `whisper-tiny` and a handful of steps so that it still runs end to end.
#
# [Lecture text](https://github.com/tuandung222/modern-asr-lectures-winter-2026/blob/main/course/12_finetuning_vi/README.md)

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
if importlib.util.find_spec("peft") is None:  # LoRA adapters
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "peft"], check=True)

# %%
import dataclasses
import math
import random
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from modern_asr.bench.runner import iter_dataset
from modern_asr.metrics import cer, wer
from modern_asr.registry import datasets
from modern_asr.text import normalize_en, normalize_vi

device = "cuda" if torch.cuda.is_available() else "cpu"
ON_GPU = device == "cuda"
random.seed(0)
np.random.seed(0)
torch.manual_seed(0)

# Budget: GPU = the real lab, CPU = a smoke run that only proves the pipeline works.
MODEL_ID = "openai/whisper-base" if ON_GPU else "openai/whisper-tiny"
N_TRAIN = 400 if ON_GPU else 16  # FLEURS-vi train utterances (each ~10 s)
N_TEST_VI = 50 if ON_GPU else 8  # FLEURS-vi test utterances for WER
N_TEST_EN = 20 if ON_GPU else 4  # LibriSpeech test-clean utterances (forgetting check)
EPOCHS = 3 if ON_GPU else 1
BATCH = 16 if ON_GPU else 4
MAX_STEPS = None if ON_GPU else 4  # CPU: stop after a handful of optimizer steps
LR = 1e-3
EVAL_BATCH = 16 if ON_GPU else 4
OUT_DIR = Path("/content" if Path("/content").exists() else tempfile.mkdtemp()) / "whisper-vi-lora"
print(f"device={device}  model={MODEL_ID}  train={N_TRAIN} utts  out={OUT_DIR}")

# %% [markdown]
# ## 1. Data: FLEURS-vi train, streamed
# The registry only ships evaluation sets, so we build a `DatasetSpec` for the *train* split by
# copying the registered `fleurs-vi` spec (same parquet branch, same `transcription` column) and
# changing the split. FLEURS splits by *sentence*, so no test sentence appears in train.

# %%
vi_test_spec = datasets()["fleurs-vi"]
vi_train_spec = dataclasses.replace(vi_test_spec, key="fleurs-vi-train", split="train")
en_test_spec = datasets()["librispeech-test-clean"]
print(vi_train_spec)

t0 = time.perf_counter()
train_raw = list(iter_dataset(vi_train_spec, limit=N_TRAIN))
test_vi = list(iter_dataset(vi_test_spec, limit=N_TEST_VI))
test_en = list(iter_dataset(en_test_spec, limit=N_TEST_EN))
print(
    f"loaded {len(train_raw)} train / {len(test_vi)} vi test / {len(test_en)} en test "
    f"in {time.perf_counter() - t0:.0f}s"
)
train_hours = sum(u.audio.size for u in train_raw) / 16_000 / 3600
print(f"train audio: {train_hours * 60:.1f} min")
for u in train_raw[:3]:
    print(f"{u.audio.size / 16_000:5.1f}s | {u.text}")

# %% [markdown]
# ### 1.1 Label policy and a cheap sanity filter
# We train on exactly the text form we score with: `normalize_vi` (NFC, lowercase, no punctuation,
# one tone-placement style). Then we drop utterances that cannot be right:
# - longer than Whisper's 30 s window (the features would be truncated but the label would not);
# - a speaking rate (characters per second) far from the median, a classic sign of a wrong or
#   truncated transcript. We use a robust z-score (median / MAD) so outliers do not hide themselves.
#
# A stronger version of this filter transcribes every training file with a good model and drops
# utterances whose WER against the label is very high (lecture section 3).


# %%
def chars_per_second(u):
    return len(normalize_vi(u.text).replace(" ", "")) / max(u.audio.size / 16_000, 1e-3)


rates = np.array([chars_per_second(u) for u in train_raw])
med = float(np.median(rates))
mad = float(np.median(np.abs(rates - med))) or 1.0
robust_z = 0.6745 * (rates - med) / mad

train = []
dropped = []
for u, z in zip(train_raw, robust_z):
    seconds = u.audio.size / 16_000
    if seconds > 29.5 or abs(z) > 3.5 or not normalize_vi(u.text):
        dropped.append((u, seconds, z))
    else:
        train.append(u)
print(f"median rate {med:.1f} chars/s; kept {len(train)}, dropped {len(dropped)}")
for u, s, z in dropped[:5]:
    print(f"  dropped {s:5.1f}s z={z:+.1f} | {u.text[:80]}")

# %% [markdown]
# **What to notice:** the dataset object is just the registry spec with another split; nothing is
# written to disk except the Hub cache. Normalizing the *labels* with the scoring normalizer means the
# model is never penalized for punctuation or casing it was never asked to produce. FLEURS
# transcriptions keep numbers as digits ("2015", "9.000"), i.e. a *written* number policy; a
# spoken-form policy would need text normalization of the labels first (lecture section 3).

# %% [markdown]
# ## 2. Model, processor and Whisper's decoder prompt
# Whisper's decoder always starts with a prompt of special tokens:
# `<|startoftranscript|> <|vi|> <|transcribe|> <|notimestamps|>` and ends with `<|endoftext|>`.
# We build the token sequence by hand (version-proof) and train with teacher forcing:
#
# - `decoder_input_ids = seq[:-1]`, `targets = seq[1:]`
# - targets for the forced prompt tokens and for padding are set to `-100` (ignored by the loss),
#   so the loss is only on the text tokens and on `<|endoftext|>`.
#
# The text gets a leading space: Whisper's byte-level BPE was trained on text where the first word
# after the prompt starts with a space, so `" xin chào"` tokenizes the way the model expects.

# %%
processor = WhisperProcessor.from_pretrained(MODEL_ID)
tok = processor.tokenizer
model = WhisperForConditionalGeneration.from_pretrained(MODEL_ID).float().to(device)

SOT, VI, TRANSCRIBE, NO_TS, EOT = tok.convert_tokens_to_ids(
    ["<|startoftranscript|>", "<|vi|>", "<|transcribe|>", "<|notimestamps|>", "<|endoftext|>"]
)
PROMPT = [SOT, VI, TRANSCRIBE, NO_TS]
MAX_TARGET = model.config.max_target_positions  # 448 for all Whisper sizes
print("prompt ids:", PROMPT, " eot:", EOT, " max target positions:", MAX_TARGET)


def encode_label(text):
    ids = tok(" " + normalize_vi(text), add_special_tokens=False).input_ids
    return (PROMPT + ids + [EOT])[:MAX_TARGET]


example = encode_label(train[0].text)
print(len(example), "tokens:", tok.convert_ids_to_tokens(example)[:12], "...")
print("round trip:", tok.decode(example, skip_special_tokens=True))
lengths = [len(encode_label(u.text)) for u in train]
print(
    f"label length: mean {np.mean(lengths):.0f}, max {max(lengths)} tokens "
    f"(Vietnamese costs several byte-level tokens per syllable)"
)


# %%
def features(batch_audio):
    feats = processor.feature_extractor(
        [a for a in batch_audio], sampling_rate=16_000, return_tensors="pt"
    ).input_features
    return feats.to(device)


def collate(utts):
    seqs = [encode_label(u.text) for u in utts]
    width = max(len(s) for s in seqs) - 1
    dec_in = torch.full((len(seqs), width), EOT, dtype=torch.long)
    targets = torch.full((len(seqs), width), -100, dtype=torch.long)
    for i, s in enumerate(seqs):
        s = torch.tensor(s)
        dec_in[i, : len(s) - 1] = s[:-1]
        targets[i, : len(s) - 1] = s[1:]
        targets[i, : len(PROMPT) - 1] = -100  # do not train on the forced <|vi|> <|transcribe|> ...
    return features([u.audio for u in utts]), dec_in.to(device), targets.to(device)


feats, dec_in, targets = collate(train[:2])
print(feats.shape, dec_in.shape, targets.shape)

# %% [markdown]
# **What to notice:** the input features are always 80 × 3000 (30 s, zero-padded) for these
# checkpoints; only the decoder side changes length. Building `decoder_input_ids` ourselves avoids
# depending on how a given `transformers` version shifts `labels` internally.

# %% [markdown]
# ## 3. Baseline WER (before fine-tuning)
# Greedy decoding with the language forced to Vietnamese (and English for the forgetting check).


# %%
@torch.no_grad()
def transcribe(m, utts, language):
    m.eval()
    hyps = []
    for i in range(0, len(utts), EVAL_BATCH):
        chunk = utts[i : i + EVAL_BATCH]
        with torch.autocast("cuda", dtype=torch.float16, enabled=ON_GPU):
            ids = m.generate(
                input_features=features([u.audio for u in chunk]),
                language=language,
                task="transcribe",
            )
        hyps += [tok.decode(x, skip_special_tokens=True).strip() for x in ids]
    return hyps


def evaluate(m, tag):
    t = time.perf_counter()
    hyp_vi = transcribe(m, test_vi, "vi")
    hyp_en = transcribe(m, test_en, "en")
    row = {
        "model": tag,
        "vi_wer": wer([u.text for u in test_vi], hyp_vi, normalize_vi),
        "vi_cer": cer([u.text for u in test_vi], hyp_vi, normalize_vi),
        "en_wer": wer([u.text for u in test_en], hyp_en, normalize_en),
        "seconds": time.perf_counter() - t,
    }
    print(
        f"{tag:>10}: VI WER {row['vi_wer']:.1%}  VI CER {row['vi_cer']:.1%}  "
        f"EN WER {row['en_wer']:.1%}  ({row['seconds']:.0f}s)"
    )
    return row, hyp_vi


baseline, base_hyps = evaluate(model, "baseline")
for u, h in list(zip(test_vi, base_hyps))[:3]:
    print(f"  ref: {normalize_vi(u.text)}\n  hyp: {normalize_vi(h)}\n")

# %% [markdown]
# **What to notice:** small multilingual Whisper models are weak on Vietnamese (the repo measured
# whisper-tiny at ~72% WER on 20 FLEURS-vi utterances, CPU) while being fine on English. That gap is
# what we try to close with a tiny amount of in-language data.

# %% [markdown]
# ## 4. Add LoRA adapters
# LoRA freezes the pretrained weight $W$ and learns a low-rank update $\Delta W = \frac{\alpha}{r} BA$
# on selected linear layers. We put adapters on the attention query/value projections of both the
# encoder and the decoder (module names `q_proj`, `v_proj` in the HF Whisper implementation).
# No `task_type` is passed, so `get_peft_model` returns a plain `PeftModel` whose `forward` simply
# forwards keyword arguments (`input_features`, `decoder_input_ids`) to Whisper.

# %%
lora_cfg = LoraConfig(
    r=32,
    lora_alpha=64,
    lora_dropout=0.05,
    target_modules=["q_proj", "v_proj"],
    bias="none",
)
peft_model = get_peft_model(model, lora_cfg)
peft_model.print_trainable_parameters()

# %% [markdown]
# ## 5. Train with a plain PyTorch loop
# AdamW on the adapter parameters only, linear warm-up then linear decay, fp16 autocast + gradient
# scaling on GPU (T4 has no fast bf16), gradient clipping at 1.0.

# %%
params = [p for p in peft_model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
steps_per_epoch = math.ceil(len(train) / BATCH)
total_steps = (
    steps_per_epoch * EPOCHS if MAX_STEPS is None else min(MAX_STEPS, steps_per_epoch * EPOCHS)
)
warmup = max(1, total_steps // 10)
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: min((s + 1) / warmup, max(0.0, (total_steps - s) / max(1, total_steps - warmup)))
)
scaler = torch.amp.GradScaler("cuda", enabled=ON_GPU)
print(f"{total_steps} optimizer steps, batch {BATCH}, warm-up {warmup}")

losses = []
step = 0
t0 = time.perf_counter()
peft_model.train()
for epoch in range(EPOCHS):
    order = list(range(len(train)))
    random.shuffle(order)
    for b in range(0, len(order), BATCH):
        if step >= total_steps:
            break
        feats, dec_in, targets = collate([train[i] for i in order[b : b + BATCH]])
        with torch.autocast("cuda", dtype=torch.float16, enabled=ON_GPU):
            logits = peft_model(input_features=feats, decoder_input_ids=dec_in).logits
        loss = F.cross_entropy(logits.float().transpose(1, 2), targets, ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        losses.append(loss.item())
        step += 1
        if step % 10 == 0 or step == total_steps:
            print(
                f"step {step:4d}/{total_steps}  loss {np.mean(losses[-10:]):.3f}  "
                f"lr {sched.get_last_lr()[0]:.2e}  {time.perf_counter() - t0:.0f}s"
            )
print(f"training took {time.perf_counter() - t0:.0f}s")

# %%
try:
    import matplotlib.pyplot as plt

    plt.figure(figsize=(6, 3))
    plt.plot(losses)
    plt.xlabel("optimizer step")
    plt.ylabel("cross-entropy (text tokens)")
    plt.title("LoRA fine-tuning loss")
    plt.tight_layout()
    plt.show()
except ImportError:
    pass

# %% [markdown]
# **What to notice:** only the adapter matrices receive gradients, so optimizer state is tiny and
# the frozen base can be shared between many adapters (one per customer or domain). The loss should
# drop quickly; whether *WER* drops is the real question.

# %% [markdown]
# ## 6. Evaluate after fine-tuning: Vietnamese gain, English forgetting
# `get_base_model()` returns the underlying `WhisperForConditionalGeneration` with the LoRA layers
# injected, so we can call the regular Whisper `generate`.

# %%
tuned, tuned_hyps = evaluate(peft_model.get_base_model(), "LoRA")
for u, h0, h1 in list(zip(test_vi, base_hyps, tuned_hyps))[:3]:
    print(
        f"  ref : {normalize_vi(u.text)}\n  base: {normalize_vi(h0)}\n  lora: {normalize_vi(h1)}\n"
    )

print(f"{'':>10}  {'VI WER':>7}  {'VI CER':>7}  {'EN WER':>7}")
for row in (baseline, tuned):
    print(f"{row['model']:>10}  {row['vi_wer']:7.1%}  {row['vi_cer']:7.1%}  {row['en_wer']:7.1%}")
if not ON_GPU:
    print(
        "CPU smoke run: only a few steps on a few utterances, so do not read anything into these numbers."
    )

# %% [markdown]
# **What to notice:** with a few hundred utterances and ~75 steps, results vary from run to run and
# 50 test utterances give a wide confidence interval (lecture 11). Look at the *direction* of the
# Vietnamese change and at the English column: forgetting shows up there first.

# %% [markdown]
# ## 7. Save the adapter and load it back
# `save_pretrained` on a `PeftModel` writes only the adapter (`adapter_config.json` +
# `adapter_model.safetensors`). To use it, load the base model and wrap it with
# `PeftModel.from_pretrained`. For deployment you can `merge_and_unload()` to fold $\Delta W$ into
# $W$ and get a plain Whisper checkpoint (same size and speed as the base).

# %%
peft_model.save_pretrained(OUT_DIR)
for f in sorted(OUT_DIR.iterdir()):
    print(f"{f.name:<32} {f.stat().st_size / 1e6:8.2f} MB")

fresh = WhisperForConditionalGeneration.from_pretrained(MODEL_ID).float().to(device)
reloaded = PeftModel.from_pretrained(fresh, OUT_DIR)
merged = reloaded.merge_and_unload()  # plain WhisperForConditionalGeneration again
check = test_vi[: min(4, len(test_vi))]
same = transcribe(merged, check, "vi") == transcribe(peft_model.get_base_model(), check, "vi")
print("merged model reproduces the trained adapter's outputs:", same)

# To publish: merged.save_pretrained(".../whisper-base-vi"); processor.save_pretrained(same dir)
# then `masr bench -m hf:<that dir or hub id> -d fleurs-vi`.

# %% [markdown]
# **What to notice:** the adapter is a few MB versus hundreds of MB for the base model. Greedy
# decoding of merged vs unmerged weights should match (tiny fp16 differences can occasionally flip a
# token on GPU).

# %% [markdown]
# ## Exercises
# See [the lecture](https://github.com/tuandung222/modern-asr-lectures-winter-2026/blob/main/course/12_finetuning_vi/README.md#12-exercises):
# compare tone-placement policies for the labels, add more target modules (`k_proj`, `out_proj`,
# `fc1`, `fc2`), mix English back in to limit forgetting, and scale the data until the gap closes.
