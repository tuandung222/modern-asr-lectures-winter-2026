# %% [markdown]
# # Lecture 03 · Encoders: lab
#
# Open up the course's small Conformer (`modern_asr.models.ConformerCTC`): trace tensor shapes
# through subsampling and blocks, count parameters per sub-module, visualize chunked attention
# masks, prove numerically that a chunked (streaming-style) encoder never looks at future audio,
# train toy models with and without chunking, and measure how attention cost grows with length.
# CPU only, a few minutes (about 1-2 minutes on a recent laptop CPU); no downloads besides the
# course package.
#
# [Lecture text](https://github.com/tuandung222/modern-asr-lectures-winter-2026/blob/main/course/03_encoders/README.md)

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
            "modern-asr @ git+https://github.com/tuandung222/modern-asr-lectures-winter-2026",
        ],
        check=True,
    )

# %%
import os
import tempfile
import time
from pathlib import Path

import matplotlib

if "IPython" not in sys.modules:  # plain `python notebooks/py/03_encoders.py`: never open windows
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from modern_asr.labs.toy_ctc import train_toy_ctc
from modern_asr.models import ConformerCTC, chunk_attention_mask
from modern_asr.models.conformer import ConformerBlock, Subsampling4x, sinusoidal_positions

torch.set_num_threads(min(8, os.cpu_count() or 1))
device = "cuda" if torch.cuda.is_available() else "cpu"
OUT = (
    Path("/content/lecture03")
    if Path("/content").exists()
    else Path(tempfile.gettempdir()) / "lecture03"
)
OUT.mkdir(parents=True, exist_ok=True)
print("torch", torch.__version__, "| device", device, "| figures ->", OUT)


def show(fig, name):
    """Save every figure; display it only inside Jupyter/Colab."""
    path = OUT / f"{name}.png"
    fig.savefig(path, dpi=110, bbox_inches="tight")
    if "IPython" in sys.modules:
        plt.show()
    else:
        print(f"(saved {path})")
    plt.close(fig)


# %% [markdown]
# ## 1. Tensor shapes, from log-mels to log-probs
#
# A batch of two "utterances": 10 s and 6 s of 80-bin log-mels (100 frames/s). The second one is
# padded to the length of the first, exactly like a real data loader does.

# %%
torch.manual_seed(0)
V, N_MELS, D, LAYERS, HEADS = 9, 80, 144, 4, 4
model = ConformerCTC(vocab_size=V, n_mels=N_MELS, d_model=D, n_layers=LAYERS, heads=HEADS).eval()

feats = torch.randn(2, 1000, N_MELS)
lengths = torch.tensor([1000, 600])


def sub_len(L):
    """The formula from the Subsampling4x docstring: L -> ((L-3)//2+1 -3)//2+1."""
    return ((L - 3) // 2 + 1 - 3) // 2 + 1


print("formula   :", [sub_len(int(L)) for L in lengths])
print("out_lengths:", Subsampling4x.out_lengths(lengths).tolist())
print(f"frame rate: 100 frames/s -> {sub_len(100 * 60) / 60:.2f} frames/s (about 40 ms per frame)")

# %% [markdown]
# Now the forward pass by hand, step by step (the same code as `ConformerCTC.forward`), with
# hooks on the sub-modules of the first block to see what happens inside it.

# %%
shapes = []


def hook(name):
    def fn(_module, _inputs, output):
        out = output[0] if isinstance(output, tuple) else output
        shapes.append((name, tuple(out.shape)))

    return fn


blk0 = model.blocks[0]
handles = [
    blk0.ff1.register_forward_hook(hook("block0.ff1 (½ FFN)")),
    blk0.attn.register_forward_hook(hook("block0.attn (MHSA)")),
    blk0.conv.pw1.register_forward_hook(hook("block0.conv.pw1 (B, 2d, T) before GLU")),
    blk0.conv.dw.register_forward_hook(hook("block0.conv.dw (B, d, T) depthwise")),
    blk0.ff2.register_forward_hook(hook("block0.ff2 (½ FFN)")),
]

with torch.no_grad():
    print(f"{'input feats':45s} {tuple(feats.shape)}")
    x, out_len = model.subsample(feats, lengths)
    print(f"{'after Subsampling4x':45s} {tuple(x.shape)}   out_len={out_len.tolist()}")
    T = x.shape[1]
    x = x + sinusoidal_positions(T, x.shape[-1])
    pad_mask = torch.arange(T)[None, :] >= out_len[:, None]
    print(
        f"{'pad_mask (True = padding)':45s} {tuple(pad_mask.shape)}  padded frames per utt: {pad_mask.sum(1).tolist()}"
    )
    for i, block in enumerate(model.blocks):
        x = block(x, pad_mask, None)
        print(f"{f'after block {i}':45s} {tuple(x.shape)}")
    manual = model.head(x).log_softmax(-1)
    print(f"{'log_probs':45s} {tuple(manual.shape)}")

for h in handles:
    h.remove()
with torch.no_grad():
    reference, _ = model(feats, lengths)
print("\ninside block 0:")
for name, shp in shapes:
    print(f"  {name:45s} {shp}")
print("\nmanual forward == model(...):", torch.allclose(manual, reference, atol=1e-6))

# %% [markdown]
# **What to notice**
# - 1000 input frames become 249 encoder frames: 4x fewer, 40 ms each. Attention now works on a
#   249 × 249 matrix instead of 1000 × 1000 (16x less).
# - The 600-frame utterance has 149 real frames; the other 100 are padding, hidden from attention
#   by `pad_mask` and zeroed before the depthwise conv.
# - `pw1` doubles the channels (2d = 288), the GLU halves them again: a learned gate.

# %% [markdown]
# ## 2. Where are the parameters?
#
# Lecture table (biases and norms ignored): FFN $8d^2$ each, MHSA $4d^2$, conv module $3d^2 + kd$.


# %%
def n_params(m):
    return sum(p.numel() for p in m.parameters())


k = blk0.conv.dw.kernel_size[0]
rows = [
    ("ff1 (½ FFN)", n_params(blk0.ff1), 8 * D * D),
    ("attn (MHSA)", n_params(blk0.attn) + n_params(blk0.attn_norm), 4 * D * D),
    ("conv module", n_params(blk0.conv), 3 * D * D + k * D),
    ("ff2 (½ FFN)", n_params(blk0.ff2), 8 * D * D),
    ("out_norm", n_params(blk0.out_norm), 0),
]
print(f"{'block-0 sub-module':16s} {'params':>9s} {'formula':>9s}")
for name, p, f in rows:
    print(f"{name:16s} {p:9,d} {f:9,d}")
print(f"{'block total':16s} {n_params(blk0):9,d}")
print()
print(f"subsampling   {n_params(model.subsample):9,d}")
print(f"{LAYERS} blocks      {sum(n_params(b) for b in model.blocks):9,d}")
print(f"CTC head      {n_params(model.head):9,d}")
print(f"TOTAL         {n_params(model):9,d}")

# %% [markdown]
# **What to notice**
# - The two half-FFNs hold about two thirds of every block's weights. Attention is the
#   *smallest* weight matrix set; its cost is in the $T^2$ activations, not in parameters.
# - The subsampling front end is not negligible: its final `Linear(64 · f, d)` is large because
#   the frequency axis is flattened into it.

# %% [markdown]
# ## 3. Positional encodings
#
# Absolute sinusoids, added once after subsampling. Low dimensions oscillate fast, high dimensions
# slowly, so every position gets a unique pattern and nearby positions get similar ones.

# %%
pe = sinusoidal_positions(250, D)
sim = pe @ pe.T / D
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].imshow(pe.T, aspect="auto", origin="lower", cmap="RdBu")
axes[0].set(title="sinusoidal_positions(250, 144)", xlabel="frame", ylabel="dimension")
axes[1].plot(sim[100])
axes[1].set(title="similarity of position 100 to every other position", xlabel="frame")
show(fig, "positions")

# %% [markdown]
# **What to notice**: the similarity peaks at the position itself and decays with distance; the
# model can therefore learn "nearby" from dot products. Relative encodings (Transformer-XL, RoPE)
# make this explicit inside attention instead of adding it to the input.

# %% [markdown]
# ## 4. Chunked attention masks
#
# `chunk_attention_mask(T, chunk, left_chunks)` returns True where attention is **blocked**.


# %%
def ascii_mask(m):
    for i, row in enumerate(m.int().tolist()):
        print(f"query {i:2d}  " + " ".join(".#"[v] for v in row))


print("T=8, chunk=2, left_chunks=0   ('#' = blocked)")
ascii_mask(chunk_attention_mask(8, chunk=2, left_chunks=0))

settings = [(None, -1), (4, -1), (4, 1), (4, 0), (1, -1)]
fig, axes = plt.subplots(1, len(settings), figsize=(4 * len(settings), 4))
for ax, (chunk, left) in zip(axes, settings, strict=True):
    m = (
        torch.zeros(24, 24, dtype=torch.bool)
        if chunk is None
        else chunk_attention_mask(24, chunk, left)
    )
    ax.imshow(~m, cmap="Greens", vmin=0, vmax=1)
    title = "full context" if chunk is None else f"chunk={chunk}, left={left}"
    ax.set(title=title, xlabel="key frame", ylabel="query frame")
fig.suptitle("allowed attention (green) for T=24")
show(fig, "chunk_masks")

for chunk, left in settings[1:]:
    m = chunk_attention_mask(400, chunk, left)
    print(
        f"chunk={chunk}, left={left:2d}: mean keys per query = {(~m).sum(1).float().mean():6.1f} of 400, "
        f"max look-ahead = {chunk - 1} frames = {(chunk - 1) * 40} ms"
    )

# %% [markdown]
# **What to notice**
# - `left=-1` gives a block lower-triangular pattern: unbounded history, look-ahead only inside
#   the chunk. `chunk=1` is the classic causal mask.
# - With `left_chunks >= 0` the number of keys per query is bounded by `(left+1)·chunk`, independent
#   of the utterance length: this is what makes cached streaming inference constant-cost per chunk.

# %% [markdown]
# ## 5. Proving causality numerically
#
# Same idea as `tests/test_models.py::test_chunked_model_is_causal_across_chunks`: change only
# input frames ≥ 150 and find the first output frame that changes. With 4x subsampling, output
# frame $t'$ sees input frames $4t' … 4t'+6$, so frame 36 is the first one that *can* see frame 150.


# %%
def first_changed(model, T_in=200, change_from=150, tol=1e-5, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(1, T_in, 40, generator=g)
    x2 = x.clone()
    x2[:, change_from:] = torch.randn(1, T_in - change_from, 40, generator=g)
    L = torch.tensor([T_in])
    with torch.no_grad():
        y1, _ = model(x, L)
        y2, _ = model(x2, L)
    diff = (y1 - y2).abs().amax(-1)[0]  # (T',)
    changed = (diff > tol).nonzero()
    return (int(changed[0]) if len(changed) else None), diff


torch.manual_seed(0)
full = ConformerCTC(vocab_size=5, n_mels=40, d_model=32, n_layers=2, heads=2).eval()
torch.manual_seed(0)
chunked = ConformerCTC(
    vocab_size=5, n_mels=40, d_model=32, n_layers=2, heads=2, chunk_size=4
).eval()

f_full, d_full = first_changed(full)
f_chunk, d_chunk = first_changed(chunked)
print("first output frame that changes, full context :", f_full)
print("first output frame that changes, chunk_size=4 :", f_chunk, "(expected 36)")
assert f_chunk is not None, "chunked model output never changed?"
assert f_chunk >= 36, "chunked model leaked future information!"

fig, ax = plt.subplots(figsize=(10, 3))
ax.semilogy(d_full.clamp_min(1e-12), label="full context")
ax.semilogy(d_chunk.clamp_min(1e-12), label="chunk_size=4 (causal conv + chunk mask)")
ax.axvline(36, color="gray", ls="--", lw=1)
ax.set(
    xlabel="output frame", ylabel="max |Δ log-prob|", title="effect of changing input frames ≥ 150"
)
ax.legend()
show(fig, "causality")

# %% [markdown]
# What if we keep the chunk mask but use a *symmetric* depthwise conv? Build a block-level demo:
# the attention mask is the same, only the conv padding differs.

# %%
torch.manual_seed(0)
leaky = ConformerCTC(vocab_size=5, n_mels=40, d_model=32, n_layers=2, heads=2, chunk_size=4).eval()
for b in leaky.blocks:  # undo causality of the conv only: pad (k-1)/2 on both sides
    kk = b.conv.dw.kernel_size[0]
    b.conv.pad = ((kk - 1) // 2, (kk - 1) // 2)
f_leaky, _ = first_changed(leaky)
print("chunk mask + symmetric conv -> first changed frame:", f_leaky, "(< 36 means a leak)")

# %% [markdown]
# **What to notice**
# - Full context: every output frame changes, even frame 0. A bidirectional encoder cannot emit
#   anything final before the utterance ends.
# - Chunked + causal conv: frames 0-35 are unaffected (differences are zero, or at most
#   floating-point noise; zeros are plotted at the 1e-12 floor). Frame 36 is both the first frame whose subsampling window reaches
#   input frame 150 and the first frame of chunk 9.
# - With the mask but a symmetric conv, future frames leak in through the convolution (7 frames per
#   layer here). Both ingredients are needed.

# %% [markdown]
# ## 6. Does streaming cost accuracy? Train on ToneSpeech
#
# `train_toy_ctc` trains a 2-layer Conformer-CTC (d=96) on the synthetic ToneSpeech data of
# Lecture 02. `chunk_size` is in encoder frames (40 ms): `None` = full context, `4` = up to 120 ms
# of look-ahead inside a chunk, `1` = strictly causal attention. Each run takes 20-60 s on a
# laptop CPU; reduce `STEPS` if you are in a hurry.

# %%
STEPS = 300
results = {}
for chunk in (None, 4, 1):
    name = "full" if chunk is None else f"chunk={chunk}"
    print(f"--- {name}")
    results[name] = train_toy_ctc(steps=STEPS, chunk_size=chunk, device=device, log_every=100)

print(f"\n{'model':10s} {'final loss':>10s} {'greedy SER':>11s} {'beam SER':>9s} {'seconds':>8s}")
for name, r in results.items():
    print(
        f"{name:10s} {r.final_loss:10.3f} {r.greedy_ser:11.2%} {r.beam_ser:9.2%} {r.seconds:8.1f}"
    )
print("\nexamples (chunk=1):")
for ref, hyp in results["chunk=1"].examples:
    print(f"  ref {ref:14s} hyp {hyp}")

# %% [markdown]
# **What to notice**
# - On ToneSpeech all three variants usually reach (near) 0% symbol error: in our CPU test run all
#   three scored 0.00% after 300 steps. Streaming costs nothing here, and that is the lesson: each
#   tone is identifiable from its own frames, and a causal CTC model can simply emit its label at
#   the *end* of the tone, after it has heard all of it.
# - On real speech the cost of causality is real (coarticulation, words disambiguated by what
#   follows) and shows up two ways: higher error, and later emission (the model learns to wait).
#   Streaming recipes therefore report latency and accuracy together (Lecture 09).
# - Compare the logged losses at step 100: the strictly causal model often starts slower. Re-run
#   with another `seed=` before concluding anything from small differences.

# %% [markdown]
# ## 7. How does cost grow with sequence length?
#
# Time one Conformer block (d=144, 4 heads) for growing $T$, with and without a chunk mask, and
# compare with the per-frame cost model from the lecture: $23d^2$ MACs (linear in $T$) plus
# $2Td$ for attention scores and weighted sums.


# %%
def time_block(block, T, attn_mask=None, reps=3):
    x = torch.randn(1, T, block.ff1.net[1].in_features)
    with torch.no_grad():
        block(x, None, attn_mask)  # warm-up
        t0 = time.perf_counter()
        for _ in range(reps):
            block(x, None, attn_mask)
    return (time.perf_counter() - t0) / reps


blk = ConformerBlock(D, HEADS).eval()
Ts = [250, 500, 1000, 2000, 4000]
t_full, t_mask = [], []
for T in Ts:
    t_full.append(time_block(blk, T))
    t_mask.append(time_block(blk, T, chunk_attention_mask(T, 4, 0)))
    lin, quad = 23 * D * D * T, 2 * T * T * D
    print(
        f"T={T:5d} ({T * 0.04:6.1f} s audio)  full {t_full[-1] * 1e3:7.1f} ms   chunk-masked "
        f"{t_mask[-1] * 1e3:7.1f} ms   attention share of MACs {quad / (lin + quad):5.1%}"
    )

fig, ax = plt.subplots(figsize=(6, 4))
ax.loglog(Ts, t_full, "o-", label="full attention")
ax.loglog(Ts, t_mask, "s--", label="chunk mask (chunk=4, left=0)")
ax.loglog(Ts, [t_full[0] * T / Ts[0] for T in Ts], ":", color="gray", label="linear reference")
ax.set(xlabel="encoder frames T", ylabel="seconds per block", title=f"one Conformer block, d={D}")
ax.legend()
show(fig, "attention_cost")
print(f"crossover where attention MACs equal the rest: T = 11.5·d = {11.5 * D:.0f} frames")

# %% [markdown]
# **What to notice**
# - At short lengths the curve is close to linear (FFNs and projections dominate); it bends
#   upwards past the crossover near $T \approx 11.5\,d$.
# - The chunk-masked run is **not** cheaper: masked scores are still computed, then discarded.
#   Only a cache-based, chunk-by-chunk runtime (Lecture 09) turns the mask into savings.
# - Exact timings depend on your CPU/GPU and thread count; the shape of the curve is the point.

# %% [markdown]
# ## 8. Frame-rate arithmetic for long audio


# %%
def attn_bytes(T, heads=8, bytes_per=2):
    return heads * T * T * bytes_per


print(
    f"{'audio':>8s} {'mel frames':>11s} {'4x frames':>10s} {'8x frames':>10s} "
    f"{'4x scores/layer':>16s} {'8x scores/layer':>16s}"
)
for minutes in (0.5, 5, 20, 60):
    mel = int(minutes * 60 * 100)
    f4, f8 = mel // 4, mel // 8
    print(
        f"{minutes:6.1f} m {mel:11,d} {f4:10,d} {f8:10,d} "
        f"{attn_bytes(f4) / 2**30:13.2f} GB {attn_bytes(f8) / 2**30:13.2f} GB"
    )
print(
    "(fp16 score matrices, 8 heads, one layer, batch 1, if materialized: fused attention kernels "
    "avoid storing them, but the compute stays quadratic)"
)

# %% [markdown]
# **What to notice**: halving the frame rate divides the score matrix by 4. This is why
# FastConformer moved to 8x subsampling and limited-context attention for long-form audio, and
# why Whisper simply cuts audio into 30-second windows (Lecture 04).

# %% [markdown]
# ## Exercises
#
# See [Lecture 03, section 9](https://github.com/tuandung222/modern-asr-lectures-winter-2026/blob/main/course/03_encoders/README.md#9-exercises).
# Good next steps from this notebook:
# 1. Train with `left_chunks` limited (you will need to add the argument to `train_toy_ctc`).
# 2. Write an 8x subsampling module and re-run sections 1 and 6.
# 3. Implement cached chunk-by-chunk inference and check it against the masked forward of section 5.
