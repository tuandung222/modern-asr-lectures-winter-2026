# %% [markdown]
# # Lecture 05 · Transducers: RNN-T, pruned RNN-T, TDT: lab
#
# Draw the RNN-T lattice, check the course's from-scratch loss against brute force and torchaudio,
# write a fast vectorized loss, size the memory wall, then build and train a tiny transducer
# (Conformer encoder from `modern_asr.models.conformer` + stateless predictor + joint) on the
# ToneSpeech toy data and greedy-decode it. Finally, look at where the alignment posterior lives in
# the lattice (the premise of pruned RNN-T) and estimate what a duration model (TDT) would save.
# CPU only, a few minutes (about 1 minute on a recent laptop CPU); no downloads besides the course
# package.
#
# [Lecture text](https://github.com/tuandung222/modern-asr-lectures-winter-2026/blob/main/course/05_transducers/README.md)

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
import math
import os
import tempfile
import time
from pathlib import Path

import matplotlib

if (
    "IPython" not in sys.modules
):  # plain `python notebooks/py/05_transducers.py`: never open windows
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch import nn

from modern_asr.data.toy import ToneSpeech, ids_to_text
from modern_asr.losses import rnnt_loss_bruteforce, rnnt_loss_single
from modern_asr.metrics import wer
from modern_asr.models.conformer import ConformerBlock, Subsampling4x, sinusoidal_positions

torch.set_num_threads(min(8, os.cpu_count() or 1))
device = "cuda" if torch.cuda.is_available() else "cpu"
OUT = (
    Path("/content/lecture05")
    if Path("/content").exists()
    else Path(tempfile.gettempdir()) / "lecture05"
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
# ## 1. The lattice
#
# Nodes $(t, u)$: frame $t$, $u$ labels emitted so far. Blank moves right (consume a frame), a label
# moves up (stay on the frame). Every path ends with a blank out of $(T-1, U)$.


# %%
def draw_lattice(ax, T, U, moves=None, labels="abc"):
    grey = {"arrowstyle": "->", "color": "lightgray", "lw": 1}
    for t in range(T):
        for u in range(U + 1):
            ax.plot(t, u, "o", color="lightgray", ms=9, zorder=1)
            if t + 1 < T:
                ax.annotate("", xy=(t + 0.85, u), xytext=(t + 0.15, u), arrowprops=grey)
            if u < U:
                ax.annotate("", xy=(t, u + 0.85), xytext=(t, u + 0.15), arrowprops=grey)
    ax.annotate("", xy=(T - 0.25, U), xytext=(T - 0.85, U), arrowprops=grey)
    ax.text(T - 0.2, U, "end", va="center")
    if moves:
        t = u = 0
        style = {"arrowstyle": "->", "color": "tab:red", "lw": 2.2}
        for m in moves:
            if m == "b":
                end = (t + 1 - 0.15, u) if t + 1 < T else (T - 0.25, u)
                ax.annotate("", xy=end, xytext=(t + 0.1, u), arrowprops=style)
                ax.text(t + 0.45, u - 0.22, "∅", color="tab:red", ha="center")
                t += 1
            else:
                ax.annotate("", xy=(t, u + 0.85), xytext=(t, u + 0.1), arrowprops=style)
                ax.text(t - 0.18, u + 0.45, labels[u], color="tab:red", ha="center")
                u += 1
    ax.set(
        xlim=(-0.5, T + 0.3),
        ylim=(-0.5, U + 0.5),
        xticks=range(T),
        yticks=range(U + 1),
        xlabel="frame t",
        ylabel="labels emitted u",
    )


T_demo, U_demo = 5, 3
path = "ybbyybbb"  # y = label, b = blank; T blanks and U labels, last move = blank
assert path.count("b") == T_demo, "a path has exactly T blanks"
assert path.count("y") == U_demo, "and U labels"
assert path[-1] == "b", "and ends with a blank"
fig, ax = plt.subplots(figsize=(7, 4))
draw_lattice(ax, T_demo, U_demo, path, labels="cab")
ax.set_title(f"RNN-T lattice T={T_demo}, U={U_demo}: one alignment of 'cab'")
show(fig, "lattice")
print("number of alignments C(T+U-1, U) =", math.comb(T_demo + U_demo - 1, U_demo))

# %% [markdown]
# **What to notice**: frame 0 emits `c` *and then* a blank; frame 2 emits two labels. CTC could not
# emit two labels on one frame, and its probabilities would not depend on what was emitted before.

# %% [markdown]
# ## 2. Loss parity: DP vs brute force vs torchaudio

# %%
torch.manual_seed(0)
V = 6
print(f"{'T':>3s} {'U':>3s} {'paths':>7s} {'DP (ours)':>12s} {'brute force':>12s}")
for T, U in [(1, 0), (2, 1), (3, 2), (4, 3), (6, 3)]:
    lp = torch.randn(T, U + 1, V, dtype=torch.float64).log_softmax(-1)
    y = torch.randint(1, V, (U,))
    dp, bf = rnnt_loss_single(lp, y), rnnt_loss_bruteforce(lp, y)
    assert torch.allclose(dp, bf)
    print(f"{T:3d} {U:3d} {math.comb(T + U - 1, U):7d} {dp.item():12.6f} {bf.item():12.6f}")

try:  # torchaudio's fused CPU/CUDA kernel; marked deprecated in recent docs, so it may be missing
    import torchaudio.functional as taF

    HAS_TA = hasattr(taF, "rnnt_loss")
except Exception as e:  # not installed, or binary mismatch with torch
    print("torchaudio unavailable:", type(e).__name__)
    HAS_TA = False

if HAS_TA:
    T, U = 8, 4
    logits = torch.randn(1, T, U + 1, V)
    target = torch.randint(1, V, (1, U), dtype=torch.int32)
    try:
        ref = taF.rnnt_loss(
            logits,
            target,
            torch.tensor([T], dtype=torch.int32),
            torch.tensor([U], dtype=torch.int32),
            blank=0,
            reduction="sum",
        )
        ours = rnnt_loss_single(
            logits[0].log_softmax(-1), target[0].long()
        )  # torchaudio normalizes logits itself
        print(
            f"\ntorchaudio {ref.item():.5f}  ours {ours.item():.5f}  |diff| {abs(ref - ours).item():.2e}"
        )
    except Exception as e:
        print("torchaudio.functional.rnnt_loss failed:", type(e).__name__, e)
        HAS_TA = False
else:
    print("\ntorchaudio.functional.rnnt_loss not available: skipping the library comparison")

# %% [markdown]
# **What to notice**: the DP equals the explicit sum over all $\binom{T+U-1}{U}$ paths. That
# number explodes (for $T=100, U=20$ it has 23 digits), the DP stays $O(TU)$.

# %% [markdown]
# ## 3. A fast loss for training: one `logcumsumexp` per label position
#
# For fixed $u$, with $B_u(t) = \sum_{k<t} \log p(\varnothing \mid k, u)$:
# $\alpha(t,u) = B_u(t) + \mathrm{logcumsumexp}_{t' \le t}\big(\alpha(t', u-1) + \log p(y_u \mid t', u-1) - B_u(t')\big)$.
# One loop over $u$, vectorized over batch and time.


# %%
def rnnt_loss_scan(log_probs, targets, T_len, U_len, blank=0):
    """log_probs (B, T, U+1, V) log-softmax of the joint; targets (B, U) padded; returns (B,) -log p(y|x)."""
    B, T, U1, _ = log_probs.shape
    blank_lp = log_probs[..., blank]  # (B, T, U+1)
    if U1 > 1:
        idx = targets[:, None, :, None].expand(B, T, U1 - 1, 1)
        emit_lp = (
            log_probs[:, :, :-1, :].gather(-1, idx).squeeze(-1)
        )  # (B, T, U): log p(y_{u+1} | t, u)
    cum_blank = torch.cat(
        [blank_lp.new_zeros(B, 1, U1), blank_lp[:, :-1].cumsum(1)], dim=1
    )  # B_u(t)
    alphas = [cum_blank[:, :, 0]]  # row u=0: blanks only
    for u in range(1, U1):
        enter = alphas[-1] + emit_lp[:, :, u - 1]  # arrive at (t, u) by a label from (t, u-1)
        cb = cum_blank[:, :, u]
        alphas.append(cb + torch.logcumsumexp(enter - cb, dim=1))
    alpha = torch.stack(alphas, dim=2)  # (B, T, U+1)
    b = torch.arange(B, device=log_probs.device)
    return -(alpha[b, T_len - 1, U_len] + blank_lp[b, T_len - 1, U_len])


# check against the readable DP on a padded batch with different lengths
torch.manual_seed(1)
Bc, Tc, Uc, Vc = 4, 12, 5, 7
lp = torch.randn(Bc, Tc, Uc + 1, Vc, dtype=torch.float64).log_softmax(-1)
tg = torch.randint(1, Vc, (Bc, Uc))
T_len = torch.tensor([12, 9, 5, 12])
U_len = torch.tensor([5, 3, 2, 0])
fast = rnnt_loss_scan(lp, tg, T_len, U_len)
slow = torch.stack(
    [rnnt_loss_single(lp[i, : T_len[i], : U_len[i] + 1], tg[i, : U_len[i]]) for i in range(Bc)]
)
print("scan :", fast.numpy().round(6))
print("DP   :", slow.numpy().round(6))
assert torch.allclose(fast, slow)

# gradients agree too
lp1 = lp.clone().requires_grad_(True)
rnnt_loss_scan(lp1, tg, T_len, U_len).sum().backward()
lp2 = lp.clone().requires_grad_(True)
sum(
    rnnt_loss_single(lp2[i, : T_len[i], : U_len[i] + 1], tg[i, : U_len[i]]) for i in range(Bc)
).backward()
print("max |grad diff|:", (lp1.grad - lp2.grad).abs().max().item())

for T, U in [(50, 6), (200, 30)]:
    x = torch.randn(1, T, U + 1, 32).log_softmax(-1)
    y = torch.randint(1, 32, (1, U))
    t0 = time.perf_counter()
    rnnt_loss_single(x[0], y[0])
    t_dp = time.perf_counter() - t0
    t0 = time.perf_counter()
    rnnt_loss_scan(x, y, torch.tensor([T]), torch.tensor([U]))
    t_sc = time.perf_counter() - t0
    print(
        f"T={T:3d} U={U:2d}: rnnt_loss_single {t_dp * 1e3:8.1f} ms | rnnt_loss_scan {t_sc * 1e3:6.1f} ms"
    )

# %% [markdown]
# **What to notice**: same values and gradients, orders of magnitude faster, because the Python
# loop runs $U$ times instead of $T \cdot U$. Padded frames and labels never influence the result:
# the recursion only flows forward and we read $\alpha$ at each utterance's own $(T_b-1, U_b)$.

# %% [markdown]
# ## 4. The memory wall
#
# The joint output is $(B, T, U+1, V)$; its gradient doubles it. Pruned RNN-T keeps only $S$ label
# states per frame.


# %%
def gb(n_floats, bytes_per=4):
    return n_floats * bytes_per / 1e9


print(
    f"{'B':>3s} {'T':>5s} {'U':>4s} {'V':>6s} {'joint fp32':>11s} {'+grad':>8s} {'pruned S=5':>11s} {'CTC (B,T,V)':>12s}"
)
for Bm, Tm, Um, Vm in [
    (1, 500, 100, 1024),
    (32, 750, 150, 1024),
    (32, 375, 150, 1024),
    (32, 750, 150, 4096),
    (8, 1500, 300, 1024),
]:
    full = Bm * Tm * (Um + 1) * Vm
    print(
        f"{Bm:3d} {Tm:5d} {Um:4d} {Vm:6d} {gb(full):8.2f} GB {gb(2 * full):5.1f} GB "
        f"{gb(Bm * Tm * 5 * Vm):8.2f} GB {gb(Bm * Tm * Vm):9.3f} GB"
    )

# %% [markdown]
# **What to notice**: a 30 s batch of 32 with a 1k vocabulary already needs ~15 GB for the joint
# logits alone, ~30 GB with gradients: CTC on the same batch needs ~0.1 GB. Halving the frame rate
# halves it; pruning to $S=5$ cuts it ~30x.

# %% [markdown]
# ## 5. A tiny transducer
#
# - **Encoder**: the course's `Subsampling4x` + 2 `ConformerBlock`s (Lecture 03), d=96.
# - **Predictor**: *stateless*: an embedding of the previous label only (blank id 0 doubles as the
#   start symbol).
# - **Joint**: $W_\text{out}\tanh(W_f f_t + W_g g_u)$.


# %%
class TinyRNNT(nn.Module):
    def __init__(self, vocab, n_mels=40, d=96, layers=2, heads=4, d_joint=128):
        super().__init__()
        self.sub = Subsampling4x(n_mels, d)
        self.blocks = nn.ModuleList(ConformerBlock(d, heads) for _ in range(layers))
        self.embed = nn.Embedding(vocab, d)  # stateless predictor: g_u = embed(y_u)
        self.enc_proj = nn.Linear(d, d_joint)
        self.pred_proj = nn.Linear(d, d_joint)
        self.out = nn.Linear(d_joint, vocab)

    def encode(self, feats, lengths):
        x, out_len = self.sub(feats, lengths)
        T = x.shape[1]
        x = x + sinusoidal_positions(T, x.shape[-1], x.device)
        pad = torch.arange(T, device=x.device)[None, :] >= out_len[:, None]
        for blk in self.blocks:
            x = blk(x, pad)
        return x, out_len

    def joint(self, enc, pred):
        """enc (B, T, d), pred (B, U+1, d) -> log-probs (B, T, U+1, V)."""
        h = torch.tanh(self.enc_proj(enc)[:, :, None, :] + self.pred_proj(pred)[:, None, :, :])
        return self.out(h).log_softmax(-1)

    def forward(self, feats, lengths, targets):
        enc, out_len = self.encode(feats, lengths)
        prev = F.pad(targets, (1, 0), value=0)  # (B, U+1): <start>=blank, y_1, ..., y_U
        return self.joint(enc, self.embed(prev)), out_len


data = ToneSpeech(seed=0)
torch.manual_seed(0)
rnnt = TinyRNNT(data.vocab_size).to(device)
print(f"parameters: {sum(p.numel() for p in rnnt.parameters()):,}")
b = data.batch(4)
lp, out_len = rnnt(b["feats"].to(device), b["lengths"].to(device), b["targets"].to(device))
print("feats", tuple(b["feats"].shape), "-> joint log-probs", tuple(lp.shape), "(B, T', U+1, V)")
print("encoder lengths", out_len.tolist(), "| target lengths", b["target_lengths"].tolist())

# %% [markdown]
# ### Training
#
# Same recipe as the CTC lab (`labs/toy_ctc.py`): AdamW, one-cycle LR, batch 16, gradient clipping.
# Loss = per-utterance RNN-T loss divided by target length, averaged. About 1-2 minutes on CPU.


# %%
def train_rnnt(model, steps=400, batch_size=16, lr=2e-3, seed=0, log_every=100):
    torch.manual_seed(seed)
    data = ToneSpeech(seed=seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.15)
    model.train()
    t0, history = time.perf_counter(), []
    for step in range(1, steps + 1):
        b = {k: v.to(device) for k, v in data.batch(batch_size).items()}
        lp, out_len = model(b["feats"], b["lengths"], b["targets"])
        per_utt = rnnt_loss_scan(lp, b["targets"], out_len, b["target_lengths"])
        loss = (per_utt / b["target_lengths"].clamp(min=1)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        history.append(loss.item())
        if log_every and step % log_every == 0:
            print(
                f"step {step:4d}  rnnt_loss/label {loss.item():.3f}  ({time.perf_counter() - t0:.0f} s)"
            )
    model.eval()
    return history


STEPS = 400
history = train_rnnt(rnnt, steps=STEPS)
fig, ax = plt.subplots(figsize=(6, 3))
ax.plot(history)
ax.set(
    xlabel="step", ylabel="RNN-T loss per label", title="training the tiny transducer", yscale="log"
)
show(fig, "rnnt_training")

# %% [markdown]
# ## 6. Greedy decoding
#
# For each frame: call the joint; if it says blank, move to the next frame; otherwise emit the
# label, update the predictor, and ask again (at most `max_symbols` labels per frame).


# %%
@torch.no_grad()
def greedy_rnnt(model, enc_t, max_symbols=5):
    """enc_t: (T, d) encoder output of one utterance -> (labels, labels per frame, joint calls)."""
    f = model.enc_proj(enc_t)
    g = model.pred_proj(model.embed(torch.tensor([0], device=enc_t.device)))[0]
    hyp, per_frame, calls = [], [], 0
    for t in range(f.shape[0]):
        n = 0
        while n < max_symbols:
            calls += 1
            k = int(model.out(torch.tanh(f[t] + g)).argmax())
            if k == 0:  # blank: next frame
                break
            hyp.append(k)
            n += 1
            g = model.pred_proj(model.embed(torch.tensor([k], device=enc_t.device)))[0]
        per_frame.append(n)
    return hyp, per_frame, calls


eval_b = ToneSpeech(seed=1000).batch(64)
with torch.no_grad():
    enc, enc_len = rnnt.encode(eval_b["feats"].to(device), eval_b["lengths"].to(device))
refs, hyps, frames_info = [], [], []
for i in range(enc.shape[0]):
    hyp, per_frame, calls = greedy_rnnt(rnnt, enc[i, : enc_len[i]])
    ref_ids = eval_b["targets"][i, : eval_b["target_lengths"][i]].tolist()
    refs.append(" ".join(ids_to_text(ref_ids)))
    hyps.append(" ".join(ids_to_text(hyp)))
    frames_info.append((per_frame, calls, len(ref_ids)))
rnnt_ser = wer(refs, hyps)
print(f"RNN-T greedy symbol error rate on 64 held-out utterances: {rnnt_ser:.2%}")
for r, h in list(zip(refs, hyps, strict=True))[:5]:
    print(f"  ref {r:14s} hyp {h}")

# %% [markdown]
# For reference, the CTC model of Lecture 02/03 with the same encoder size, data and number of
# steps (set `COMPARE_CTC = False` to save a minute):

# %%
COMPARE_CTC = True
if COMPARE_CTC:
    from modern_asr.labs.toy_ctc import train_toy_ctc

    ctc = train_toy_ctc(steps=STEPS, device=device, log_every=0)
    print(
        f"CTC greedy SER {ctc.greedy_ser:.2%} | CTC beam SER {ctc.beam_ser:.2%} | RNN-T greedy SER {rnnt_ser:.2%}"
    )

# %% [markdown]
# Where are the RNN-T errors? Split the test set by whether the reference contains the same
# symbol twice in a row (`a a`):

# %%
has_repeat = [any(a == b for a, b in zip(r.split(), r.split()[1:], strict=False)) for r in refs]
for flag, label in [(True, "with an adjacent repeat"), (False, "without repeats")]:
    sel = [(r, h) for r, h, f in zip(refs, hyps, has_repeat, strict=True) if f == flag]
    if sel:
        r_, h_ = zip(*sel, strict=True)
        print(f"{len(sel):2d} utterances {label:24s} RNN-T SER {wer(list(r_), list(h_)):6.2%}")

# %% [markdown]
# **What to notice**
# - The transducer learns this task without any frame alignment, just like CTC. On ToneSpeech
#   (random symbols, no "language") the predictor has nothing useful to model, so do not expect
#   RNN-T to beat CTC here: its advantage appears with real text, where label history matters.
# - In our CPU test run (seed 0, 400 steps) CTC reached 0% and RNN-T about 8%, almost all from
#   **dropped repeats** (`g f a a e` → `g f a e`). A likely reason: after emitting `a`, the joint
#   sees the same predictor state at the onset of a second `a` tone as during the rest of the
#   first one, so the encoder must mark tone *onsets* explicitly. CTC avoids this by emitting `a`
#   on every frame of a tone and separating repeats with a blank in the silent gap. More steps,
#   or a richer encoder, usually close the gap; check the split above on your run.
# - Exact error rates vary by seed and hardware; rerun with another `seed` before concluding.

# %% [markdown]
# ## 7. Where does the alignment posterior live? (the pruned RNN-T premise)
#
# Autograd through `rnnt_loss_single`: $-\partial \mathcal{L} / \partial \log p(k \mid t,u)$ is the
# posterior probability of using arc $(t,u,k)$. Summed over $k$ it is the probability that the
# alignment visits node $(t, u)$. Compare a trained and an untrained model on the same utterance.


# %%
def node_occupancy(model, i=0):
    feats = eval_b["feats"][i : i + 1].to(device)
    L = eval_b["lengths"][i : i + 1].to(device)
    U = int(eval_b["target_lengths"][i])
    y = eval_b["targets"][i : i + 1, :U].to(device)
    with torch.no_grad():
        lp, out_len = model(feats, L, y)
    T = int(out_len[0])
    lp1 = lp[0, :T, : U + 1].detach().double().cpu().requires_grad_(True)
    rnnt_loss_single(lp1, y[0].cpu()).backward()
    return (-lp1.grad).sum(-1)  # (T, U+1)


def band_mass(occ, S):
    """Fraction of total node occupancy kept by the best window of S label states per frame."""
    U1 = occ.shape[1]
    S = min(S, U1)
    windows = torch.stack([occ[:, s : s + S].sum(1) for s in range(U1 - S + 1)], dim=1)
    return float(windows.max(1).values.sum() / occ.sum())


torch.manual_seed(0)
untrained = TinyRNNT(data.vocab_size).to(device).eval()
occ_trained, occ_untrained = node_occupancy(rnnt), node_occupancy(untrained)
print(
    f"sum of node occupancy = T + U: {occ_trained.sum():.2f} = {occ_trained.shape[0]} + {occ_trained.shape[1] - 1}"
)
for S in (1, 2, 3, 4):
    print(
        f"band of S={S} label states per frame keeps {band_mass(occ_trained, S):6.1%} (trained) "
        f"vs {band_mass(occ_untrained, S):6.1%} (untrained) of the posterior mass"
    )

fig, axes = plt.subplots(1, 2, figsize=(12, 3.5))
for ax, occ, title in [(axes[0], occ_untrained, "untrained"), (axes[1], occ_trained, "trained")]:
    im = ax.imshow(occ.T, origin="lower", aspect="auto", cmap="viridis", vmin=0, vmax=1)
    ax.set(
        title=f"node occupancy, {title} model ('{refs[0].replace(' ', '')}')",
        xlabel="frame t",
        ylabel="u",
    )
fig.colorbar(im, ax=axes)
show(fig, "occupancy")

# %% [markdown]
# **What to notice**: the untrained model spreads the posterior over the whole lattice; the trained
# one concentrates it on a thin staircase, the learned alignment. A band of a few label states per
# frame keeps almost all of the mass, which is why pruned RNN-T can skip the rest of the joint.

# %% [markdown]
# ## 8. TDT intuition: how many joint calls could durations save?
#
# Greedy RNN-T calls the joint once per emitted label plus once per frame (the blank that advances
# time). An idealized duration model (TDT with maximum duration $D$) could cover a run of $r$
# blank-only frames in $\lceil r / D \rceil$ calls. This is a back-of-the-envelope count on *our*
# alignments, not a trained TDT.


# %%
def tdt_calls(per_frame, D):
    calls, run = 0, 0
    for n in per_frame:
        if n == 0:
            run += 1
            continue
        calls += math.ceil(run / D) + n  # skip the blank run, then emit n labels
        run = 0
    return calls + math.ceil(run / D)


tot_rnnt = sum(c for _, c, _ in frames_info)
tot_frames = sum(len(pf) for pf, _, _ in frames_info)
blank_frames = sum(sum(1 for n in pf if n == 0) for pf, _, _ in frames_info)
print(f"{tot_frames} frames, {blank_frames / tot_frames:.0%} of them emit nothing")
print(f"greedy RNN-T joint calls: {tot_rnnt}")
for D in (2, 4, 8):
    tot_tdt = sum(tdt_calls(pf, D) for pf, _, _ in frames_info)
    print(f"idealized TDT, max duration {D}: {tot_tdt} calls ({tot_rnnt / tot_tdt:.1f}x fewer)")

# %% [markdown]
# **What to notice**: most frames emit nothing, so skipping them is where the speed is. The TDT
# paper reports up to 2.82x faster inference than conventional transducers on speech; the saving
# grows with the fraction of blank frames, and shrinks with an 8x encoder that already has fewer
# frames.

# %% [markdown]
# ## 9. (Optional) Parakeet-TDT with NeMo
#
# A real FastConformer-TDT model (`nvidia/parakeet-tdt-0.6b-v3`, 25 European languages, no
# Vietnamese). NeMo is a **heavy install** (several minutes and many packages) and the model needs a
# GPU to be pleasant, so this cell is **off by default**. Set `RUN_PARAKEET = True` on a GPU runtime
# to try it; failures are reported, not raised.

# %%
RUN_PARAKEET = False
if RUN_PARAKEET and torch.cuda.is_available():
    try:
        if importlib.util.find_spec("nemo") is None:
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "-q", "nemo_toolkit[asr]"], check=True
            )
        if importlib.util.find_spec("datasets") is None:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "datasets"], check=True)
        from modern_asr.bench.runner import iter_dataset
        from modern_asr.registry import datasets, load_backend
        from modern_asr.text import normalize

        backend = load_backend("parakeet-tdt-0.6b-v3")
        utts = list(iter_dataset(datasets()["librispeech-test-clean"], limit=20))
        outs = [backend.transcribe(u.audio, language="en") for u in utts]
        p_wer = wer([u.text for u in utts], [o.text for o in outs], lambda s: normalize(s, "en"))
        rtfx = sum(o.audio_seconds for o in outs) / sum(o.compute_seconds for o in outs)
        print(
            f"Parakeet-TDT-0.6b-v3 on 20 LibriSpeech test-clean utts: WER {p_wer:.2%}, RTFx {rtfx:.0f} (batch 1)"
        )
    except Exception as e:
        print("Parakeet section failed:", type(e).__name__, str(e)[:300])
else:
    print(
        "Parakeet section skipped (set RUN_PARAKEET = True on a GPU runtime; NeMo install takes minutes)."
    )

# %% [markdown]
# ## Exercises
#
# See [Lecture 05, section 12](https://github.com/tuandung222/modern-asr-lectures-winter-2026/blob/main/course/05_transducers/README.md#12-exercises).
# Quick extensions of this notebook:
# 1. Replace the stateless predictor by an `nn.LSTM` and retrain (section 5).
# 2. Vectorize `rnnt_loss_single` along anti-diagonals and add it to the timing in section 3.
# 3. Implement the TDT loss for durations {0, 1, 2} and check it by brute force on tiny lattices.
