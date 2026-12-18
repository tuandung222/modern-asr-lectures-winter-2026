# %% [markdown]
# # Lecture 02 · Connectionist Temporal Classification: lab
#
# Compute the CTC forward (α) table by hand on a 3-frame example, check it against our
# `ctc_loss_single` and `torch.nn.functional.ctc_loss`, prove by brute force that CTC sums over all
# alignments (and that its gradient is "softmax minus alignment posterior"), then train a tiny
# Conformer-CTC on synthetic tone "speech" with **no frame labels**, look at its spiky posteriors and
# compare greedy decoding with prefix beam search. CPU only, ~1-3 minutes, no downloads except the
# optional last section (a ~360 MB pretrained CTC model, to see peaky posteriors on real speech).
#
# [Lecture text](https://github.com/tuandung222/modern-asr-lectures-winter-2026/blob/main/course/02_ctc/README.md)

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
import itertools
import math
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from modern_asr.decoding import greedy_decode, prefix_beam_search
from modern_asr.losses import ctc_loss, ctc_loss_single

torch.set_num_threads(min(8, os.cpu_count() or 1))
torch.manual_seed(0)
BLANK = 0

# %% [markdown]
# ## 1. The collapse function B
#
# B merges repeated labels, then removes blanks. Many alignments map to the same label sequence.

# %%
SYMS = "_ab"  # id 0 = blank "_", 1 = "a", 2 = "b"


def collapse(path: tuple[int, ...], blank: int = BLANK) -> tuple[int, ...]:
    out, prev = [], None
    for k in path:
        if k != prev and k != blank:
            out.append(k)
        prev = k
    return tuple(out)


def show(ids) -> str:
    return "".join(SYMS[i] for i in ids) or "∅"


for s in ["aab", "a_b", "ab_", "a_a", "aaa", "___"]:
    path = tuple(SYMS.index(c) for c in s)
    print(f"B({s}) = {show(collapse(path))}")

# %% [markdown]
# ## 2. A worked example: the α table by hand
#
# Three frames, vocabulary {_, a, b}, target **y = "ab"**. Extended sequence l' = `_ a _ b _`
# (length 2U + 1 = 5). The network's per-frame probabilities:
#
# | frame | p(_) | p(a) | p(b) |
# |---|---|---|---|
# | t=1 | 0.5 | 0.4 | 0.1 |
# | t=2 | 0.4 | 0.3 | 0.3 |
# | t=3 | 0.3 | 0.1 | 0.6 |

# %%
P = np.array([[0.5, 0.4, 0.1], [0.4, 0.3, 0.3], [0.3, 0.1, 0.6]])
target = [1, 2]  # "ab"


def alpha_table(
    P: np.ndarray, target: list[int], blank: int = BLANK
) -> tuple[np.ndarray, list[int]]:
    """Probability-space forward recursion, exactly as on the blackboard (fine for tiny T)."""
    ext = [blank]
    for y in target:
        ext += [y, blank]
    T, L = P.shape[0], len(ext)
    A = np.zeros((T, L))
    A[0, 0] = P[0, ext[0]]  # start in the leading blank ...
    if L > 1:
        A[0, 1] = P[0, ext[1]]  # ... or directly in y1
    for t in range(1, T):
        for s in range(L):
            a = A[t - 1, s] + (A[t - 1, s - 1] if s >= 1 else 0.0)
            if s >= 2 and ext[s] != blank and ext[s] != ext[s - 2]:
                a += A[t - 1, s - 2]  # skip over a blank between two *different* labels
            A[t, s] = a * P[t, ext[s]]
    return A, ext


A, ext = alpha_table(P, target)
print("states:  " + "  ".join(f"{SYMS[k]:>6}" for k in ext))
for t in range(A.shape[0]):
    print(f"t={t + 1}:   " + "  ".join(f"{v:6.3f}" for v in A[t]))
p_hand = A[-1, -1] + A[-1, -2]
print(
    f"\np(y|x) = alpha_T(last blank) + alpha_T(last label) = {A[-1, -1]:.3f} + {A[-1, -2]:.3f} = {p_hand:.3f}"
)
print(f"-ln p(y|x) = {-math.log(p_hand):.6f}")

# %% [markdown]
# Same number from our log-space implementation and from PyTorch:

# %%
logP = torch.tensor(P, dtype=torch.float64).log()
ours = ctc_loss_single(logP, torch.tensor(target))
torch_ref = F.ctc_loss(
    logP[:, None, :],
    torch.tensor([target]),
    torch.tensor([3]),
    torch.tensor([2]),
    blank=BLANK,
    reduction="sum",
)
print(f"hand:  {-math.log(p_hand):.6f}\nours:  {ours.item():.6f}\ntorch: {torch_ref.item():.6f}")
assert abs(ours.item() + math.log(p_hand)) < 1e-9 and abs(torch_ref.item() - ours.item()) < 1e-9

# %% [markdown]
# ## 3. Brute force: CTC really sums over alignments


# %%
def brute_force(P: np.ndarray, target: list[int]) -> tuple[float, list[tuple[str, float]]]:
    T, C = P.shape
    total, paths = 0.0, []
    for path in itertools.product(range(C), repeat=T):
        if collapse(path) == tuple(target):
            p = float(np.prod([P[t, k] for t, k in enumerate(path)]))
            total += p
            paths.append((show(path).replace("∅", ""), p))
    return total, paths


total, paths = brute_force(P, target)
for s, p in paths:
    print(f"  {s}  {p:.3f}")
print(f"sum over {len(paths)} alignments = {total:.3f}  (α table gave {p_hand:.3f})")

# %% [markdown]
# A bigger random case: T = 7, 4 classes, target with a repeated label `[1, 2, 2]`
# (4^7 = 16,384 paths). Also check that p(y|x) over *all* label sequences y sums to 1.

# %%
T, C = 7, 4
logits = torch.randn(T, C, dtype=torch.float64)
lp = logits.log_softmax(-1)
Pr = lp.exp().numpy()
tgt = [1, 2, 2]

total_bf, _ = brute_force(Pr, tgt)
print(f"brute force p(y|x) = {total_bf:.6e}")
print(f"exp(-ctc_loss)     = {math.exp(-ctc_loss_single(lp, torch.tensor(tgt)).item()):.6e}")

by_label: dict[tuple[int, ...], float] = {}
for path in itertools.product(range(C), repeat=T):
    y = collapse(path)
    by_label[y] = by_label.get(y, 0.0) + float(np.prod([Pr[t, k] for t, k in enumerate(path)]))
print(
    f"{len(by_label)} distinct label sequences, total probability = {sum(by_label.values()):.12f}"
)
best = sorted(by_label.items(), key=lambda kv: -kv[1])[:3]
print("most probable label sequences:", [(list(y), round(p, 4)) for y, p in best])

# %% [markdown]
# **What to notice**: the α recursion is just a dynamic-programming way to add up exponentially many
# path probabilities in O(T·U) time. Because every path collapses to exactly one y, CTC defines a
# proper distribution over label sequences.

# %% [markdown]
# ## 4. The gradient: softmax minus alignment posterior
#
# For logits $u_t$ and $y_t = \mathrm{softmax}(u_t)$:
# $\partial(-\ln p(\mathbf y|\mathbf x)) / \partial u_t(k) = y_t(k) - \gamma_t(k)$, where
# $\gamma_t(k)$ is the posterior probability (over alignments of **y**) that frame t emits k.
# Check it by brute force against autograd.

# %%
x = logits.clone().requires_grad_(True)
loss = ctc_loss_single(x.log_softmax(-1), torch.tensor(tgt))
(grad_autograd,) = torch.autograd.grad(loss, x)

gamma = np.zeros((T, C))
for path in itertools.product(range(C), repeat=T):
    if collapse(path) == tuple(tgt):
        p = float(np.prod([Pr[t, k] for t, k in enumerate(path)]))
        for t, k in enumerate(path):
            gamma[t, k] += p
gamma /= gamma.sum(1, keepdims=True)  # each frame: normalize by p(y|x)
grad_formula = Pr - gamma
print(
    "max |autograd - (softmax - gamma)| =",
    float(np.abs(grad_autograd.numpy() - grad_formula).max()),
)
print("\ngamma (rows = frames, cols = _ a b c):\n", np.round(gamma, 3))

# %% [markdown]
# **What to notice**: the gradient pushes each frame's softmax towards the *soft* alignment γ that
# the current model itself believes in. No forced alignment is ever supplied; the model bootstraps
# its own. That feedback loop is also why CTC outputs become peaky (Section 7).

# %% [markdown]
# ## 5. Repeats need a blank; T must be long enough

# %%
for tt in [2, 3]:
    lp_rep = torch.tensor(P[:tt]).log()
    ours_rep = ctc_loss_single(lp_rep, torch.tensor([1, 1]))
    torch_rep = F.ctc_loss(
        lp_rep[:, None],
        torch.tensor([[1, 1]]),
        torch.tensor([tt]),
        torch.tensor([2]),
        reduction="sum",
    )
    print(f"target 'aa', T={tt}: ours {ours_rep.item():.4g}, torch {torch_rep.item():.4g}")
print("T=3: the only alignment is a_a ->", 0.4 * 0.4 * 0.1)

# %% [markdown]
# **What to notice**: "aa" needs at least 3 frames (`a _ a`). With T=2 no alignment exists:
# PyTorch returns `inf` (use `zero_infinity=True` in training to skip such samples); our
# implementation returns a huge finite number (1e30) because it uses −1e30 instead of −∞ to keep
# gradients NaN-free. In general CTC needs T ≥ U + (number of adjacent repeats in y).

# %% [markdown]
# ## 6. Train a Conformer-CTC on synthetic tone "speech"
#
# `ToneSpeech` renders each symbol a…h as a short tone at its own pitch, with random durations,
# gaps, loudness and noise. The model only ever sees the *sequence* of symbols, never where they are.

# %%
from modern_asr.audio import log_mel
from modern_asr.data.toy import ALPHABET, ToneSpeech, ids_to_text

demo = ToneSpeech(seed=7)
wave, symbols = demo.sample()
print(
    "symbols:",
    ids_to_text(symbols),
    "| seconds:",
    round(wave.size / 16_000, 2),
    "| alphabet:",
    ALPHABET,
)
fig, ax = plt.subplots(figsize=(10, 3))
ax.imshow(
    log_mel(torch.from_numpy(wave), n_mels=40).numpy(), origin="lower", aspect="auto", cmap="magma"
)
ax.set(
    title=f"ToneSpeech log-mel for '{ids_to_text(symbols)}' (40 mels, 10 ms frames)",
    xlabel="frame",
    ylabel="mel bin",
)
plt.show()

# %% [markdown]
# `train_toy_ctc` is the function behind `masr toy-train`. It returns metrics, not the model, so we
# wrap the model class to keep a handle on the instance it builds. 300 steps took 8 s on an
# Apple-silicon laptop CPU in our run; expect up to a minute or two on slower CPUs.

# %%
import modern_asr.labs.toy_ctc as toy_lab
from modern_asr.labs.toy_ctc import train_toy_ctc
from modern_asr.models import ConformerCTC

built: list[ConformerCTC] = []


class KeepModel(ConformerCTC):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        built.append(self)


toy_lab.ConformerCTC = KeepModel  # train_toy_ctc looks the class up at call time
try:
    res = train_toy_ctc(steps=300, batch_size=16, device="cpu", seed=0, log_every=50)
    model = built[-1]
    res_short = train_toy_ctc(steps=40, batch_size=16, device="cpu", seed=0, log_every=0)
    weak_model = built[-1]
finally:
    toy_lab.ConformerCTC = ConformerCTC

print(
    f"\n300 steps: loss {res.final_loss:.3f} | greedy SER {res.greedy_ser:.1%} | "
    f"beam SER {res.beam_ser:.1%} | {res.seconds:.0f}s"
)
print(
    f" 40 steps: loss {res_short.final_loss:.3f} | greedy SER {res_short.greedy_ser:.1%} | "
    f"beam SER {res_short.beam_ser:.1%} | {res_short.seconds:.0f}s"
)
for ref, hyp in res.examples:
    print(f"  ref: {ref:<14} hyp: {hyp}")

# %% [markdown]
# **What to notice**: SER (symbol error rate) is WER computed over symbols. After a few hundred
# steps the model usually transcribes most test utterances correctly, although it was never told
# where any tone starts or ends. Exact numbers vary with hardware and library versions.

# %% [markdown]
# ## 7. Peaky posteriors
#
# Feed one fresh utterance and plot the per-frame posteriors (40 ms per output frame after the 4×
# subsampling), above the input features.


# %%
def featurize(wave: np.ndarray) -> torch.Tensor:
    f = log_mel(torch.from_numpy(wave), 16_000, n_mels=40).T  # same recipe as ToneSpeech.batch
    return (f - f.mean(0)) / (f.std(0) + 1e-5)


def posteriors(m: ConformerCTC, wave: np.ndarray) -> np.ndarray:
    feats = featurize(wave)
    with torch.no_grad():
        lp, out_len = m(feats[None], torch.tensor([feats.shape[0]]))
    return lp[0, : out_len[0]].numpy()


test = ToneSpeech(seed=2024)
wave, symbols = test.sample()
lp_trained = posteriors(model.eval(), wave)

fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
feats = featurize(wave).T.numpy()
axes[0].imshow(
    feats, origin="lower", aspect="auto", cmap="magma", extent=[0, feats.shape[1] * 0.01, 0, 40]
)
axes[0].set(title=f"input (target '{ids_to_text(symbols)}')", ylabel="mel bin")
tt = np.arange(lp_trained.shape[0]) * 0.04
probs = np.exp(lp_trained)
axes[1].plot(tt, probs[:, 0], "k--", lw=1, label="blank")
for k in sorted(set(symbols)):
    axes[1].plot(tt, probs[:, k], lw=2, label=ALPHABET[k - 1])
axes[1].set(xlabel="time (s)", ylabel="posterior", title="CTC posteriors after 300 steps")
axes[1].legend(ncol=8, fontsize=8)
plt.tight_layout()
plt.show()

arg = lp_trained.argmax(-1)
print("frame-wise argmax:", "".join("_" if k == 0 else ALPHABET[k - 1] for k in arg))
print(
    f"blank wins on {np.mean(arg == 0):.0%} of frames; greedy -> '{ids_to_text(greedy_decode(lp_trained))}'"
)

# %% [markdown]
# **What to notice**: blank wins on the gaps between tones, and each symbol fires as a short run of
# output frames inside its tone. In this toy a tone lasts 80-200 ms (2-5 output frames of 40 ms) and
# the model often labels most of it, so the runs are plateaus rather than single-frame spikes; how
# "peaky" CTC gets depends on the data and the frame rate (compare with real speech in Section 10).
# CTC does not promise where inside the allowed region a label fires: the loss is indifferent to it.

# %% [markdown]
# ## 8. Greedy vs prefix beam search
#
# Greedy takes the best *path*; prefix beam search approximates the best *label sequence* by summing
# over the paths of each prefix. The textbook case where they disagree (from `tests/test_ctc.py`):

# %%
lp2 = np.log(np.array([[0.6, 0.4], [0.6, 0.4]]))
best, score = prefix_beam_search(lp2, beam_size=4)[0]
print("greedy:", greedy_decode(lp2), " (path '__' has p = 0.36)")
print("beam  :", list(best), f" (label 'a' = paths a_, _a, aa: p = {math.exp(score):.2f})")

# %% [markdown]
# On the under-trained (40-step) model, posteriors are flatter, so the two decoders can disagree:


# %%
def ser_on(
    m: ConformerCTC, n: int = 64, seed: int = 4242, beam: int = 8
) -> tuple[float, float, int]:
    from modern_asr.metrics import wer

    data = ToneSpeech(seed=seed)
    refs, g_hyps, b_hyps, differ = [], [], [], 0
    for _ in range(n):
        w, sym = data.sample()
        lp_ = posteriors(m.eval(), w)
        g = greedy_decode(lp_)
        b = list(prefix_beam_search(lp_, beam_size=beam)[0][0])
        differ += g != b
        refs.append(" ".join(ids_to_text(sym)))
        g_hyps.append(" ".join(ids_to_text(g)))
        b_hyps.append(" ".join(ids_to_text(b)))
    return wer(refs, g_hyps), wer(refs, b_hyps), differ


for name, m in [("40 steps", weak_model), ("300 steps", model)]:
    g_ser, b_ser, differ = ser_on(m)
    print(
        f"{name:>9}: greedy SER {g_ser:6.1%} | beam(8) SER {b_ser:6.1%} | "
        f"decoders disagree on {differ}/64 utterances"
    )

lp_weak = posteriors(weak_model, wave)
print("\n40-step model on the plotted utterance:")
print("  greedy:", ids_to_text(greedy_decode(lp_weak)))
for ids, sc in prefix_beam_search(lp_weak, beam_size=8)[:3]:
    print(f"  beam  : {ids_to_text(list(ids)):<10} log score {sc:.2f}")
print("  ref   :", ids_to_text(symbols))

# %% [markdown]
# **What to notice**: without a language model, beam search over a CTC model usually changes little
# once the model is confident, because one path dominates each label sequence. It matters more for
# uncertain models and becomes essential once we add an LM or hotword biasing (Lecture 06).

# %% [markdown]
# ## 9. Our loss inside a real batch
#
# `ctc_loss` (from scratch, batched by a Python loop) agrees with PyTorch on model outputs too.

# %%
batch = ToneSpeech(seed=99).batch(4)
with torch.no_grad():
    lp_b, out_len = model(batch["feats"], batch["lengths"])
args = (lp_b.transpose(0, 1).double(), batch["targets"], out_len, batch["target_lengths"])
print("ours :", ctc_loss(*args).item())
print("torch:", F.ctc_loss(*args).item())

# %% [markdown]
# ## 10. Optional: peaky posteriors on real speech
#
# `facebook/wav2vec2-base-960h` is a wav2vec 2.0 encoder fine-tuned with CTC on 960 h of LibriSpeech;
# it outputs one distribution over 32 symbols (characters, `|` = word boundary, `<pad>` = blank) every
# 20 ms. Downloads ~360 MB and streams one utterance; skipped with a message if anything fails.
# (The load report lists `masked_spec_embed` as missing: it is only used for pretraining-style
# masking and does not affect inference.)


# %%
def label_runs(arg: np.ndarray, blank: int) -> list[int]:
    """Lengths of runs of identical non-blank labels in a frame-wise argmax."""
    runs, prev = [], None
    for k in arg.tolist():
        if k != blank and k == prev:
            runs[-1] += 1
        elif k != blank:
            runs.append(1)
        prev = k
    return runs


try:
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

    from modern_asr.bench.runner import iter_dataset
    from modern_asr.registry import datasets

    w2v_id = "facebook/wav2vec2-base-960h"
    processor = Wav2Vec2Processor.from_pretrained(w2v_id)
    w2v = Wav2Vec2ForCTC.from_pretrained(w2v_id).eval()
    real = next(iter_dataset(datasets()["librispeech-test-clean"], limit=1))
    clip = real.audio[: 4 * 16_000]  # first 4 s
    inputs = processor(clip, sampling_rate=16_000, return_tensors="pt")
    with torch.no_grad():
        lp_real = w2v(inputs.input_values).logits[0].log_softmax(-1).numpy()
    blank_id = w2v.config.pad_token_id
    vocab = processor.tokenizer.convert_ids_to_tokens(list(range(lp_real.shape[1])))

    arg_real = lp_real.argmax(-1)
    print("frame-wise argmax (20 ms per char, _ = blank):")
    print("".join("_" if k == blank_id else vocab[k] for k in arg_real))
    print("greedy:", processor.batch_decode(arg_real[None])[0])
    runs_real = label_runs(arg_real, blank_id)
    runs_toy = label_runs(lp_trained.argmax(-1), 0)
    print(
        f"\nreal speech : blank wins on {np.mean(arg_real == blank_id):.0%} of frames, "
        f"mean label run {np.mean(runs_real):.2f} frames"
    )
    print(
        f"toy (Sec. 7): blank wins on {np.mean(lp_trained.argmax(-1) == 0):.0%} of frames, "
        f"mean label run {np.mean(runs_toy):.2f} frames"
    )

    n_show = 80  # first 1.6 s, so individual frames are visible
    probs_real = np.exp(lp_real[:n_show])
    t_real = np.arange(n_show) * 0.02
    nonblank = probs_real.copy()
    nonblank[:, blank_id] = 0
    plt.figure(figsize=(12, 3.5))
    plt.plot(t_real, probs_real[:, blank_id], "k--", lw=1, label="blank")
    plt.plot(t_real, nonblank.max(-1), lw=1.5, marker=".", label="best non-blank")
    for i in range(n_show):
        if arg_real[i] != blank_id:
            plt.text(t_real[i], 1.05, vocab[arg_real[i]], ha="center", fontsize=8)
    plt.ylim(0, 1.15)
    plt.xlabel("time (s)")
    plt.ylabel("posterior")
    plt.title(f"{w2v_id}: CTC posteriors on real speech (first 1.6 s)")
    plt.legend(loc="lower right")
    plt.show()
except Exception as err:
    print(f"optional section skipped ({type(err).__name__}: {err})")
    print("needs `transformers` (pip install 'modern-asr[hf]') and internet access to the Hub")

# %% [markdown]
# **What to notice**: on real speech at 20 ms per frame, most characters fire on one or two frames,
# separated by blanks: this is the classic spiky CTC picture. The word-boundary symbol `|` is a
# label like any other. Greedy decoding is already a good transcript, with no language model.

# %% [markdown]
# ## Exercises
#
# See [Lecture 02 · Exercises](https://github.com/tuandung222/modern-asr-lectures-winter-2026/blob/main/course/02_ctc/README.md#12-exercises):
# implement the β recursion, check α·β sums, measure where the spikes land, and break T ≥ U.
