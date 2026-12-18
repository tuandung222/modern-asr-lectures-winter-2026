# Lecture 02 · Connectionist Temporal Classification 🧪

> **Level** intermediate · **Time** ~3.5 h (reading + lab) ·
> **Prerequisites** Lecture 01; softmax, log-sum-exp, dynamic programming ·
> **Runtime** CPU · _Last updated: 2026-12-18 23:16 (GMT+7)_

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/02_ctc.ipynb)

**Code:** [`losses/ctc.py`](../../src/modern_asr/losses/ctc.py),
[`decoding/ctc.py`](../../src/modern_asr/decoding/ctc.py), [`labs/toy_ctc.py`](../../src/modern_asr/labs/toy_ctc.py),
[`data/toy.py`](../../src/modern_asr/data/toy.py) · **Tests:** [`tests/test_ctc.py`](../../tests/test_ctc.py)

## Learning objectives
- **State** the alignment problem and how CTC sidesteps it with a blank symbol and a collapse function.
- **Derive** the forward (α) recursion, including the skip rule, and **compute** it by hand on a
  three-frame example.
- **Implement** the CTC loss in log space and **verify** values and gradients against PyTorch and
  against brute-force enumeration of alignments.
- **Explain** the gradient as "softmax minus alignment posterior" and what it implies for peaky
  outputs.
- **Compare** greedy decoding with prefix beam search and **train** a Conformer-CTC on a laptop CPU
  without any frame-level labels.

## 1. Motivation

Lecture 01 turned audio into about 100 feature vectors per second. The transcript "hello world" has
11 characters. A neural network can easily output one distribution per frame, but which frames
correspond to which characters? Nobody labels that: training sets come as (audio, text) pairs.

Before end-to-end models, hybrid HMM systems answered the question with a separate model: a
GMM-HMM produced a **forced alignment** (a label for every frame), and the neural network was then
trained with frame-wise cross-entropy against it. That pipeline needs pronunciation lexicons,
several training stages and an alignment that is itself an estimate.

**Connectionist Temporal Classification** (Graves, Fernández, Gomez & Schmidhuber, 2006) removes the
alignment from the training data altogether: it defines the probability of a transcript as a sum
over *all* frame-level alignments that could produce it, and computes that sum exactly with dynamic
programming. The network learns where the labels are by itself. CTC is still everywhere in 2026:
CTC heads on Conformer/FastConformer encoders (NVIDIA's Parakeet-CTC models), hybrid
transducer-plus-CTC training, auxiliary CTC losses in attention encoder-decoders (Kim et al., 2017),
and CTC-based forced alignment (used, for example, to build the MMS training data; Pratap et al.,
2023).

## 2. The alignment problem

Inputs: $\mathbf x = (x_1, \dots, x_T)$ encoder frames. Target: $\mathbf y = (y_1, \dots, y_U)$ labels
from a vocabulary $\mathcal V$ (characters, subwords, phones), usually $U \ll T$. An **alignment**
assigns one symbol to every frame. Two difficulties:

1. **Variable speed.** The same word can last 10 or 60 frames; frames per label vary within and
   across utterances.
2. **Repeated labels and silence.** If frames just carried labels, "aab" (3 frames) could mean "ab"
   (a slow "a") or "aab". Pauses between words need a label too.

```mermaid
flowchart LR
    X["x₁ … x_T<br/>(frames)"] --> N["encoder + softmax<br/>p_t(k), k ∈ V ∪ {_}"]
    N --> A["alignment a = (a₁ … a_T)<br/>one symbol per frame"]
    A -->|"B: merge repeats, drop _"| Y["y = (y₁ … y_U)"]
```

## 3. CTC: a blank and a collapse function

CTC adds a **blank** symbol `_` (index 0 in this repo) to the vocabulary and defines the **collapse
function** $\mathcal B$: first merge consecutive repeated symbols, then remove blanks.

| alignment $\mathbf a$ | $\mathcal B(\mathbf a)$ |
|---|---|
| `aab`, `abb`, `a_b`, `_ab`, `ab_` | `ab` |
| `a_a` | `aa` |
| `aaa`, `_a_`, `a__` | `a` |
| `___` | ∅ (empty) |

The blank solves both problems: it absorbs silence and "in-between" frames, and it **separates
repeated labels** (`a_a` → "aa", whereas `aa` → "a").

The network outputs, for every frame, a distribution $p_t(k)$ over $\mathcal V \cup \{\_\}$. CTC
assumes the frame outputs are **conditionally independent given the input**, so an alignment has
probability $\prod_t p_t(a_t)$, and

$$p(\mathbf y \mid \mathbf x) = \sum_{\mathbf a \in \mathcal B^{-1}(\mathbf y)} \ \prod_{t=1}^{T} p_t(a_t),
\qquad \mathcal L_\text{CTC} = -\ln p(\mathbf y \mid \mathbf x).$$

Since every alignment collapses to exactly one label sequence, $\sum_{\mathbf y} p(\mathbf y|\mathbf x) = 1$:
CTC is a proper distribution over transcripts (the notebook checks this by enumeration).

The conditional independence assumption is CTC's main strength (outputs for all frames are computed
in parallel; decoding can be a per-frame argmax) and its main weakness (no dependency between output
labels, i.e. no built-in language model; Lecture 06 adds one at decoding time).

## 4. The forward algorithm

$|\mathcal B^{-1}(\mathbf y)|$ grows exponentially with $T$, so we never enumerate it. Instead,
build the **extended label sequence** by putting a blank around every label:

$$\mathbf l' = (\_, y_1, \_, y_2, \_, \dots, \_, y_U, \_), \qquad L = |\mathbf l'| = 2U + 1.$$

Every valid alignment is a path through a $T \times L$ lattice that moves monotonically through
$\mathbf l'$. Let $\alpha_t(s)$ be the total probability of all path prefixes that cover frames
$1..t$ and end in state $s$ of $\mathbf l'$ (1-indexed below).

**Initialization.** A path starts either in the leading blank or directly in $y_1$:

$$\alpha_1(1) = p_1(\_), \qquad \alpha_1(2) = p_1(y_1), \qquad \alpha_1(s) = 0 \ \text{for } s > 2.$$

**Recursion.** From frame $t-1$ to $t$, a path can **stay** in $s$, **step** from $s-1$, or **skip**
from $s-2$ over a blank:

$$\alpha_t(s) = \Big(\alpha_{t-1}(s) + \alpha_{t-1}(s-1) + \mathbb 1[\text{skip ok}]\ \alpha_{t-1}(s-2)\Big)\; p_t(l'_s),$$

$$\text{skip ok} \iff l'_s \neq \_ \ \text{ and } \ l'_s \neq l'_{s-2}.$$

- You may not skip *into* a blank (blanks are optional, so there is nothing to skip to).
- You may not skip between **equal** labels: going straight from the first `a` to the second `a` in
  "aa" would be a repeat, which $\mathcal B$ merges. That is why "aa" needs a blank between the a's.

**Termination.** A valid path ends in the last label or the trailing blank:

$$p(\mathbf y \mid \mathbf x) = \alpha_T(L) + \alpha_T(L-1).$$

Cost: $O(T \cdot U)$ time instead of exponential.

**Feasibility.** Each label needs one frame, and each pair of equal adjacent labels needs an extra
blank frame, so CTC requires $T \ge U + R$, where $R$ is the number of adjacent repeats in
$\mathbf y$. Otherwise $p(\mathbf y|\mathbf x) = 0$ and the loss is infinite.

```mermaid
flowchart LR
    s1["_"] --> s2["a"] --> s3["_"] --> s4["b"] --> s5["_"]
    s2 -.->|skip, since a ≠ b| s4
```

### 4.1 A worked example
Vocabulary {`_`, `a`, `b`}, target **"ab"**, $T = 3$, $\mathbf l' = (\_, a, \_, b, \_)$. Network
outputs:

| frame | $p(\_)$ | $p(a)$ | $p(b)$ |
|---|---|---|---|
| $t=1$ | 0.5 | 0.4 | 0.1 |
| $t=2$ | 0.4 | 0.3 | 0.3 |
| $t=3$ | 0.3 | 0.1 | 0.6 |

The α table (rows = frames, columns = states of $\mathbf l'$):

| | `_` (s=1) | `a` (s=2) | `_` (s=3) | `b` (s=4) | `_` (s=5) |
|---|---|---|---|---|---|
| $t=1$ | 0.5 | 0.4 | 0 | 0 | 0 |
| $t=2$ | 0.5·0.4 = **0.200** | (0.4+0.5)·0.3 = **0.270** | (0+0.4)·0.4 = **0.160** | (0+0+0.4)·0.3 = **0.120** | 0 |
| $t=3$ | 0.2·0.3 = **0.060** | (0.27+0.2)·0.1 = **0.047** | (0.16+0.27)·0.3 = **0.129** | (0.12+0.16+0.27)·0.6 = **0.330** | (0+0.12)·0.3 = **0.036** |

At $t=2$, state `b` uses the skip from `a` (allowed: `b` ≠ `_` and `b` ≠ `a`).

$$p(\text{"ab"} \mid \mathbf x) = \alpha_3(5) + \alpha_3(4) = 0.036 + 0.330 = 0.366, \qquad \mathcal L = -\ln 0.366 = 1.0051.$$

Check by brute force. The five alignments of length 3 that collapse to "ab":

| alignment | probability |
|---|---|
| `_ab` | 0.5 · 0.3 · 0.6 = 0.090 |
| `a_b` | 0.4 · 0.4 · 0.6 = 0.096 |
| `aab` | 0.4 · 0.3 · 0.6 = 0.072 |
| `abb` | 0.4 · 0.3 · 0.6 = 0.072 |
| `ab_` | 0.4 · 0.3 · 0.3 = 0.036 |
| **sum** | **0.366** |

$\alpha_3(4) = 0.330$ is exactly the sum of the four paths ending in `b`, and $\alpha_3(5) = 0.036$ is
`ab_`. For the target "aa" with the same three frames, the only alignment is `a_a`, with probability
$0.4 \cdot 0.4 \cdot 0.1 = 0.016$; with two frames there is none. The notebook reproduces all of these
numbers and gets the same loss (1.005122) from the hand table, our implementation and PyTorch.

### 4.2 Log space
Products of hundreds of probabilities underflow, so implementations work with $\ln \alpha$ and
replace sums by **log-sum-exp**: $\ln(e^a + e^b) = \max(a,b) + \ln(1 + e^{-|a-b|})$.

#### Code walkthrough: `ctc_loss_single`
`src/modern_asr/losses/ctc.py`:

```python
def ctc_loss_single(log_probs: torch.Tensor, target: torch.Tensor, blank: int = 0) -> torch.Tensor:
    """log_probs: (T, C) log-softmax outputs; target: (U,) label ids (no blanks). Returns -log p(y|x)."""
    T = log_probs.shape[0]
    U = target.shape[0]
    L = 2 * U + 1
    ext = torch.full((L,), blank, dtype=torch.long, device=log_probs.device)
    ext[1::2] = target
    allow_skip = torch.zeros(L, dtype=torch.bool, device=log_probs.device)
    if L > 2:
        allow_skip[2:] = (ext[2:] != blank) & (ext[2:] != ext[:-2])

    neg = torch.full((L,), NEG, dtype=log_probs.dtype, device=log_probs.device)
    k = min(2, L)  # a path may start with the first blank or with y1
    alpha = torch.cat([log_probs[0, ext[:k]], neg[k:]])

    pad1 = torch.full((1,), NEG, dtype=log_probs.dtype, device=log_probs.device)
    pad2 = torch.full((2,), NEG, dtype=log_probs.dtype, device=log_probs.device)
    for t in range(1, T):
        stay = alpha
        step = torch.cat([pad1, alpha[:-1]])
        skip = torch.where(allow_skip, torch.cat([pad2, alpha[:-2]]), neg)
        alpha = torch.logsumexp(torch.stack([stay, step, skip]), dim=0) + log_probs[t, ext]

    if L == 1:
        return -alpha[0]
    return -torch.logaddexp(alpha[L - 1], alpha[L - 2])
```

- `ext[1::2] = target` builds $\mathbf l'$: blanks at even positions, labels at odd ones (0-indexed).
- `allow_skip` is the skip rule, precomputed once for all frames: not a blank, not equal to the label
  two positions back.
- The recursion is **vectorized over states** and loops only over time. `stay`, `step` and `skip`
  are the three predecessors, built by shifting `alpha` right by 0, 1 and 2 positions; padding with
  `NEG` means "no predecessor".
- `NEG = -1e30` instead of `-inf`: `logsumexp` over all-`-inf` entries yields NaN gradients;
  a large finite number keeps the gradient finite. The price: an infeasible target returns a loss of
  about 1e30 instead of `inf` (PyTorch returns `inf`).
- `L == 1` is the empty target: the only path is all blanks.
- No hand-written backward pass: autograd differentiates through the recursion. `test_ctc.py` checks
  values **and gradients** against `torch.nn.functional.ctc_loss`, including a target with a repeated
  label (`[1, 2, 2]`).

#### Code walkthrough: batching and reduction
```python
    losses = []
    for b in range(log_probs.shape[1]):
        T_b, U_b = int(input_lengths[b]), int(target_lengths[b])
        losses.append(ctc_loss_single(log_probs[:T_b, b], targets[b, :U_b], blank))
    loss = torch.stack(losses)
    if reduction == "sum":
        return loss.sum()
    if reduction == "mean":
        return (loss / target_lengths.clamp(min=1).to(loss.dtype)).mean()
    return loss
```

`ctc_loss` mirrors PyTorch's signature: `log_probs` is **time-major** `(T, B, C)`, padded frames and
padded labels are cut off with the per-utterance lengths, and `reduction="mean"` divides each loss by
its *target length* before averaging over the batch (PyTorch's convention, which keeps long and short
utterances on a similar scale).

## 5. The gradient: softmax minus alignment posterior

Define the backward variable $\beta_t(s)$ as the total probability of completing a path from state
$s$ at frame $t$ through frames $t+1..T$ (emissions after $t$ only). Then
$\alpha_t(s)\,\beta_t(s)$ is the total probability of all valid paths that pass through state $s$ at
frame $t$, and for every $t$:

$$p(\mathbf y \mid \mathbf x) = \sum_{s=1}^{L} \alpha_t(s)\,\beta_t(s).$$

The **alignment posterior** that frame $t$ emits symbol $k$ is

$$\gamma_t(k) = \frac{1}{p(\mathbf y \mid \mathbf x)} \sum_{s:\ l'_s = k} \alpha_t(s)\,\beta_t(s).$$

With $p_t = \mathrm{softmax}(u_t)$, the gradient of the loss with respect to the logits is
remarkably simple:

$$\frac{\partial \mathcal L_\text{CTC}}{\partial u_t(k)} = p_t(k) - \gamma_t(k).$$

Compare with frame-wise cross-entropy against a fixed alignment, whose gradient is
$p_t(k) - \mathbb 1[k = a_t]$. CTC replaces the hard target with a **soft alignment computed by the
model itself**: an EM-like loop in which the current model proposes where the labels are, and the
update makes the network more confident in that proposal. The notebook computes $\gamma$ by brute
force over all $4^7$ paths of a random example and matches autograd to about 1e-16.

## 6. Peaky behaviour

Trained CTC models on speech are typically **peaky**: blank has the highest probability on most
frames, and each label appears as a sharp spike lasting one or a few frames. Zeyer, Schlüter & Ney
(2021) study when and why this happens. An intuition: blank is allowed between every pair of labels,
so in most alignments it covers most frames and collects most of the posterior mass early in
training; the self-reinforcing gradient of Section 5 then sharpens whatever the model already
prefers.

Consequences:
- **Fast decoding**: greedy decoding is almost always right about *which* labels; many frames can
  be skipped once blank is confident.
- **Timing is not guaranteed**: the loss is indifferent to *where* inside the allowed region a label
  fires, so spikes can be delayed relative to the acoustics (worse with large right context). Use CTC
  timestamps with care; forced alignment (Lecture 10) constrains them.
- **Subsampling is tolerated**: spikes need only one frame per label, so encoders can run at 25 or
  12.5 frames/s (4× or 8× subsampling) as long as $T \ge U + R$ still holds.

**What the lab shows.** In our toy task each symbol is a steady tone of 80-200 ms, which is 2-5
output frames after 4× subsampling. In our runs the trained model labels most of each tone rather
than a single frame: blank wins on roughly half the frames (the gaps), and a symbol's run lasts
about 2.6 output frames on average, nearly unchanged between 100 and 1000 training steps. So
"peaky" is a tendency that depends on the data and the frame rate, not a law. The notebook's
optional last section runs a pretrained English character CTC model (wav2vec 2.0 base fine-tuned on
LibriSpeech, 20 ms frames) on real speech: there, most characters fire on one or two frames between
runs of blanks, which is the familiar spiky picture. In our run on 4 s of a LibriSpeech utterance,
blank won 53 % of the frames and a character run lasted 1.5 frames on average (toy: 2.7).

## 7. Decoding

The ideal decoder finds $\arg\max_{\mathbf y} p(\mathbf y \mid \mathbf x)$, a sum over alignments for
each candidate $\mathbf y$. That search is intractable in general; two approximations are standard.

### 7.1 Greedy (best path)
Take the argmax symbol at every frame, then collapse. This finds the most probable *alignment*, not
the most probable *label sequence*.

#### Code walkthrough: `greedy_decode`
`src/modern_asr/decoding/ctc.py`:

```python
def greedy_decode(log_probs: np.ndarray, blank: int = 0) -> list[int]:
    """log_probs: (T, C). Collapse repeats, then remove blanks."""
    best = np.asarray(log_probs).argmax(axis=-1)
    out: list[int] = []
    prev = -1
    for k in best.tolist():
        if k != prev and k != blank:
            out.append(k)
        prev = k
    return out
```

`prev` tracks the previous *frame's* symbol, including blanks, so `a _ a` emits two a's while `a a`
emits one: this one loop is exactly $\mathcal B$.

**When greedy is wrong.** Two frames, $p(\_) = 0.6$, $p(a) = 0.4$ on both. Greedy picks `__` (0.36)
and outputs ∅. But "a" collects three alignments, `a_`, `_a`, `aa`:
$0.24 + 0.24 + 0.16 = 0.64 > 0.36$. The best label sequence is "a" (`test_beam_beats_greedy_on_classic_example`).

### 7.2 Prefix beam search
Keep the `beam_size` best **prefixes** (collapsed label sequences), each with two scores: $p_b$, the
probability of all alignments of this prefix that end in **blank**, and $p_{nb}$, those that end in
its **last label**. The split matters for repeats: extending prefix "a" with another `a` stays "a" if
the path ended in `a`, but becomes "aa" if it ended in blank. Prefix beam search was introduced for
CTC by Hannun et al. (2014); the repo's version also supports LM shallow fusion (Lecture 06).

#### Code walkthrough: `prefix_beam_search`
```python
        for prefix, (pb, pnb) in beams.items():
            for k in candidates.tolist():
                p = frame[k]
                if k == blank:
                    e = nxt[prefix]
                    e[0] = _lse(e[0], pb + p, pnb + p)
                    continue
                last = prefix[-1] if prefix else None
                new = (*prefix, k)
                if new not in lm_cache:
                    lm_cache[new] = lm_cache[prefix] + (lm(prefix, k) if lm else 0.0)
                e = nxt[new]
                if k == last:
                    # repeated label: only a path that ended in blank can start a new token
                    e[1] = _lse(e[1], pb + p)
                    same = nxt[prefix]  # collapsing "a a" -> "a"
                    same[1] = _lse(same[1], pnb + p)
                else:
                    e[1] = _lse(e[1], pb + p, pnb + p)
        ranked = sorted(nxt.items(), key=lambda kv: total(kv[0], *kv[1]), reverse=True)
        beams = {k: (v[0], v[1]) for k, v in ranked[:beam_size]}
```

- **Blank** keeps the prefix unchanged and moves all its mass to $p_b$.
- **A new label** $k \neq$ last extends the prefix from both $p_b$ and $p_{nb}$.
- **A repeated label** $k =$ last: from $p_b$ it starts a new token (prefix + k); from $p_{nb}$ it
  is the same token continuing, so the mass stays on the old prefix's $p_{nb}$.
- `total` (defined above the loop) ranks prefixes by
  $\ln(p_b + p_{nb}) + \lambda \ln p_\text{LM} + \text{bonus}\cdot|\text{prefix}|$; with no LM it is
  just the prefix probability. `token_prune` only expands the top-20 symbols of each frame.

On a confident model, one alignment dominates each label sequence and beam search rarely changes
the output. In our lab runs, a 40-step model gave a slightly lower symbol error rate with beam
search than with greedy decoding (by roughly one to one and a half points of symbol error rate), and
the 300-step model gave identical outputs (results vary). The
real payoff of beam search comes with an external LM or contextual biasing (Lecture 06).

## 8. Training without alignments: the toy lab

The lab trains a real Conformer-CTC on a laptop CPU in well under a minute (8 s for 300 steps in
our run on Apple silicon), with zero downloads.

**Data.** `ToneSpeech` (`src/modern_asr/data/toy.py`) is a synthetic language: each symbol a…h is a
Hann-shaped tone at its own pitch, with random duration, gaps, loudness and noise:

```python
for s in symbols:
    dur = rng.uniform(0.08, 0.2)
    t = np.arange(int(sr * dur)) / sr
    f = self.base_hz + self.step_hz * (s - 1)
    env = np.hanning(t.size)
    parts.append((rng.uniform(0.2, 0.9) * env * np.sin(2 * np.pi * f * t)).astype(np.float32))
    parts.append(np.zeros(int(sr * rng.uniform(0.03, 0.12)), dtype=np.float32))
```

Symbol $s$ sits at $300 + 180(s-1)$ Hz (300 Hz to 1560 Hz). The model receives 40-bin log-mels with
per-utterance CMVN (Lecture 01) and the symbol sequence; it is never told where a tone starts.

**Model and loop.** `train_toy_ctc` (`src/modern_asr/labs/toy_ctc.py`) builds a 2-layer, 96-dim
Conformer with 4× subsampling (Lecture 03) and trains it with AdamW and a one-cycle schedule:

```python
for step in range(1, steps + 1):
    b = {k: v.to(device) for k, v in data.batch(batch_size).items()}
    log_probs, out_len = model(b["feats"], b["lengths"])
    loss = loss_fn(log_probs.transpose(0, 1), b["targets"], out_len, b["target_lengths"], blank=0)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    sched.step()
```

- Every step draws a fresh batch: the data is infinite, so there is no overfitting in the usual sense.
- The model returns batch-first `(B, T', V)` log-probabilities; `transpose(0, 1)` makes them
  time-major for the CTC loss. `out_len` are the lengths *after* subsampling: passing the input
  lengths instead is a classic bug.
- `loss_fn` is `torch.nn.functional.ctc_loss` or, with `own_ctc=True`, our `ctc_loss` (same curve,
  slower because of the Python loops).
- Evaluation decodes 64 fresh utterances with greedy and prefix beam search and reports the symbol
  error rate (SER, i.e. WER over symbols).

## 9. CTC among the other approaches

| | CTC | RNN-T / TDT (Lecture 05) | Attention encoder-decoder (Lecture 04) |
|---|---|---|---|
| Output dependency | none: frames are conditionally independent | on previous labels (prediction network) | fully autoregressive |
| Alignment | monotonic, ≤ 1 label per frame | monotonic, several labels per frame allowed | none explicit (attention) |
| Needs $T \ge U + R$ | yes | no | no |
| Streaming | natural | natural | hard |
| Decoding cost | lowest (one forward pass + argmax) | low | highest (one decoder pass per token) |
| Implicit LM | none | weak | strong |
| Typical failure | spelling/grammar errors without an LM | rare-word errors | hallucinations, repeated or skipped text |

Hybrids combine them: joint CTC-attention training and decoding (Kim et al., 2017), transducers with
an auxiliary CTC head, and CTC prefix scores used to keep attention decoders monotonic.

## 10. Lab

Notebook: [`notebooks/02_ctc.ipynb`](../../notebooks/02_ctc.ipynb) (source
[`notebooks/py/02_ctc.py`](../../notebooks/py/02_ctc.py)). CPU only, no downloads (only the course
package itself on Colab), except the optional last section, which downloads a ~360 MB pretrained CTC
model and streams one utterance. Without that section the notebook took about 20 s on an
Apple-silicon laptop CPU; budget a few minutes on a slower CPU.

1. **The collapse function** on a few strings.
2. **The α table by hand** for the worked example above, in probability space, then the same loss
   from `ctc_loss_single` and `F.ctc_loss` (all three print 1.005122).
3. **Brute force**: enumerate the 27 alignments of the worked example, then all 16,384 alignments of
   a random 7-frame, 4-class example with a repeated label; confirm $p(\mathbf y|\mathbf x)$ matches
   and that the probabilities of all collapsed sequences sum to 1.
4. **The gradient** "softmax − γ" from brute-force posteriors vs autograd (agreement ~1e-16).
5. **Repeats and feasibility**: target "aa" with $T = 2$ (PyTorch `inf`, ours 1e30) and $T = 3$
   (0.016, the single alignment `a_a`).
6. **Train** with `train_toy_ctc` for 300 steps (and a deliberately under-trained 40-step model).
   Our run: CTC loss 0.002 and 0 % greedy SER after 300 steps; results vary with hardware and
   library versions.
7. **Posteriors** of the trained model over one utterance, above its features; frame-wise argmax.
8. **Greedy vs prefix beam search**: the textbook 0.6/0.4 example, then both decoders on 64
   utterances for the weak and the trained model.
9. **Batched loss**: our `ctc_loss` vs PyTorch on real model outputs.
10. **Optional, real speech**: posteriors of `facebook/wav2vec2-base-960h` (a character CTC model) on
    a LibriSpeech utterance; blank share and label run lengths compared with the toy model.

Equivalent CLI:

```bash
uv run masr toy-train --steps 400            # tiny Conformer-CTC on synthetic tones, CPU
uv run masr toy-train --steps 400 --own-ctc  # same, with our from-scratch loss (slower, same curve)
uv run pytest tests/test_ctc.py              # values + gradients vs PyTorch, greedy, beam
```

## 11. Common pitfalls
- **Batch-first log-probs.** `F.ctc_loss` expects `(T, B, C)`. Passing `(B, T, C)` silently trains
  on nonsense (no shape error when `B` and `T` happen to be valid). Transpose, as `toy_ctc.py` does.
- **Probabilities instead of log-probabilities.** The loss expects `log_softmax` outputs. Softmax or
  raw logits give a wrong loss without an error.
- **Wrong lengths.** Use the encoder's *output* lengths after subsampling, not the feature lengths;
  otherwise the loss reads padded frames.
- **Blank index mismatch.** The blank must be the same index in the model head, the loss
  (`blank=0`) and the decoder. A vocabulary that puts a real character at 0 trains fine and decodes
  garbage.
- **`T < U + R`.** Too much subsampling, very fast speech or long subword sequences make some
  utterances infeasible: PyTorch returns `inf` and the gradients become NaN. Use
  `zero_infinity=True`, filter such utterances, or subsample less. Count them before training.
- **Expecting CTC timestamps to be accurate.** Spikes can be early or late; use forced alignment if
  timing matters.
- **Reading too much into beam search without an LM.** Equal greedy and beam outputs are normal for a
  confident CTC model; it is not a bug in the beam.
- **Unnormalized transcripts.** If training text mixes cases, punctuation or Unicode forms, the model
  must learn arbitrary distinctions that the audio does not contain. Normalize first (Lecture 00).

## 12. Exercises
1. ★ Print the frame-wise argmax of the trained toy model for several utterances. Where do the label
   runs sit relative to the tones? (Each output frame covers 40 ms.)
   <details><summary>Hint</summary><code>ToneSpeech.render</code> does not return the tone positions;
   recover them from the energy envelope of the waveform (e.g. frame RMS above a threshold) and
   convert to output frames by dividing the 10 ms frame index by 4.</details>
2. ★ Make $T < U + R$ for one utterance (e.g. target `[1, 1, 1]` with $T = 4$). What does PyTorch
   return, with and without `zero_infinity=True`? What does `ctc_loss_single` return, and why?
   <details><summary>Hint</summary>Three a's need `a_a_a`, i.e. 5 frames. PyTorch: <code>inf</code>
   (or 0 with <code>zero_infinity=True</code>). Ours: about 1e30, because unreachable states hold
   <code>NEG = -1e30</code> rather than −∞.</details>
3. ★★ Implement the β recursion (the mirror image of α, run from $T$ down to 1) and verify that
   $\sum_s \alpha_t(s)\beta_t(s) = p(\mathbf y|\mathbf x)$ for every $t$ on the worked example.
   <details><summary>Hint</summary>With β excluding the emission at t:
   $\beta_T(L) = \beta_T(L-1) = 1$; $\beta_t(s) = \sum_{s' \in \{s, s+1, s+2^*\}} \beta_{t+1}(s')\,p_{t+1}(l'_{s'})$,
   with the skip to $s+2$ allowed under the same rule seen from the other side.</details>
4. ★★ Turn the α recursion into **Viterbi forced alignment**: replace `logsumexp` with `max`, keep
   back-pointers, and backtrace from the better of the two final states. Plot the alignment of a toy
   utterance over its spectrogram.
5. ★★ Train with `own_ctc=True` and compare the loss curve and wall time with PyTorch's
   implementation. Why is ours slower, and where does the time go?
6. ★★★ Write an `lm(prefix, k)` callable for `prefix_beam_search` that penalizes immediate repeats of
   a symbol, decode the 40-step model's outputs with `lm_weight` in {0, 0.5, 1, 2}, and plot SER
   against the weight. When does the LM hurt?
7. ★★★ Train with `chunk_size=4` (streaming-style attention, Lecture 09). How much accuracy do you
   lose, and does the timing of the label runs change?

## 13. Check your understanding
1. Why can't CTC represent "aa" without a blank between the two a's?
2. For the target "hello", what is $L$, and what is the minimum number of frames?
3. Why is the skip $s-2 \to s$ forbidden when $l'_s = l'_{s-2}$, and why is skipping into a blank
   never needed?
4. Interpret $\partial \mathcal L / \partial u_t(k) = p_t(k) - \gamma_t(k)$ in one sentence.
5. Give a case where greedy decoding and the most probable label sequence differ.
6. Why does CTC suit streaming better than an attention encoder-decoder?

<details><summary>Answers</summary>

1. $\mathcal B$ merges consecutive repeats, so `aa` collapses to "a"; only `a_a` (or longer variants
   with blanks between the a's) collapses to "aa".
2. $U = 5$, $L = 2U + 1 = 11$. "hello" has one adjacent repeat ("ll"), so $T \ge 5 + 1 = 6$.
3. Skipping between equal labels would produce an alignment in which they are adjacent, which
   $\mathcal B$ merges into one label. Blanks are optional states, so a path never needs to *jump to*
   one; it can always reach the next label directly.
4. The gradient pushes each frame's output distribution towards the model's own posterior
   alignment over all valid paths, like cross-entropy against a soft, self-estimated alignment.
5. Two frames with $p(\_) = 0.6$, $p(a) = 0.4$: greedy outputs ∅ (0.36) but "a" has probability
   0.64 summed over `a_`, `_a`, `aa`.
6. Each frame's output depends only on the encoder at that frame, so labels can be emitted as soon as
   the encoder has seen enough audio; there is no decoder that must attend over the whole utterance.

</details>

## 14. Further reading
- ⭐ Graves, A., Fernández, S., Gomez, F., Schmidhuber, J. (2006). *Connectionist Temporal
  Classification: Labelling Unsegmented Sequence Data with Recurrent Neural Networks*. ICML 2006.
  [DOI:10.1145/1143844.1143891](https://doi.org/10.1145/1143844.1143891).
- ⭐ Hannun, A. (2017). *Sequence Modeling with CTC*. Distill.
  [distill.pub/2017/ctc](https://distill.pub/2017/ctc/). The best visual introduction.
- Graves, A. (2012). *Supervised Sequence Labelling with Recurrent Neural Networks*. Studies in
  Computational Intelligence 385, Springer. (Chapter 7 is CTC, with the full gradient derivation.)
- Hannun, A. Y., Maas, A. L., Jurafsky, D., Ng, A. Y. (2014). *First-Pass Large Vocabulary
  Continuous Speech Recognition using Bi-Directional Recurrent DNNs*.
  [arXiv:1408.2873](https://arxiv.org/abs/1408.2873). Prefix beam search with an LM.
- Amodei, D., et al. (2016). *Deep Speech 2: End-to-End Speech Recognition in English and Mandarin*.
  ICML 2016. [arXiv:1512.02595](https://arxiv.org/abs/1512.02595).
- Zeyer, A., Schlüter, R., Ney, H. (2021). *Why does CTC result in peaky behavior?*
  [arXiv:2105.14849](https://arxiv.org/abs/2105.14849).
- Kim, S., Hori, T., Watanabe, S. (2017). *Joint CTC-Attention based End-to-End Speech Recognition
  using Multi-task Learning*. ICASSP 2017. [arXiv:1609.06773](https://arxiv.org/abs/1609.06773).
- Graves, A. (2012). *Sequence Transduction with Recurrent Neural Networks*.
  [arXiv:1211.3711](https://arxiv.org/abs/1211.3711). RNN-T, CTC's successor (Lecture 05).
- Pratap, V., et al. (2023). *Scaling Speech Technology to 1,000+ Languages*.
  [arXiv:2305.13516](https://arxiv.org/abs/2305.13516). Uses CTC forced alignment at scale.
- Gulati, A., et al. (2020). *Conformer: Convolution-augmented Transformer for Speech Recognition*.
  Interspeech 2020. [arXiv:2005.08100](https://arxiv.org/abs/2005.08100). The encoder of the lab.

## Vietnamese corner
- **Choice of output units.** A character CTC model for Vietnamese can use precomposed letters
  (NFC: "ệ" is one symbol) or base letters plus combining marks (NFD: "e" + circumflex + dot below).
  NFC gives a larger vocabulary but shorter targets; NFD shares the base letters and tone marks across
  vowels but makes $U$ longer, which tightens $T \ge U + R$ after subsampling. Whichever you choose,
  normalize *all* training transcripts to that form: a model cannot learn that two byte sequences for
  "ệ" are the same symbol.
- **One tone-placement convention.** "hòa" and "hoà" are the same syllable written two ways. Mixed
  conventions in training text turn one acoustic event into two competing targets. Map transcripts
  with `normalize_vi_tone_placement` (Lecture 00) before training, and evaluate with the same style.
- **Subword units.** Vietnamese is written as space-separated syllables, so syllable-level or BPE
  vocabularies make targets short and CTC-friendly; character models need a larger frame rate budget.
  Lecture 07 fine-tunes a pretrained encoder with a CTC head on Vietnamese.
- **Repeats are rare but real.** Full reduplication ("xanh xanh", "từ từ") creates repeated *syllables*;
  with syllable- or word-level units, CTC needs a blank frame between them, exactly like "ll" in
  "hello".

← [Lecture 01](../01_audio_features/README.md) · [Course index](../README.md) · [Lecture 03](../03_encoders/README.md) →
