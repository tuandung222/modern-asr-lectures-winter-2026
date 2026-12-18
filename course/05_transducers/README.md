# Lecture 05 · Transducers: RNN-T, pruned RNN-T, TDT 🧪

> **Level** intermediate → advanced · **Time** ~3.5 h (reading + lab) ·
> **Prerequisites** Lecture 02, 03 · **Runtime** CPU · _Last updated: 2026-12-18 22:50 (GMT+7)_

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/05_transducers.ipynb)

**Code:** [`losses/rnnt.py`](../../src/modern_asr/losses/rnnt.py) · **Tests:** `tests/test_rnnt.py` ·
reuses [`models/conformer.py`](../../src/modern_asr/models/conformer.py) as the encoder

## Learning objectives
- **Describe** the three parts of a transducer (encoder, predictor, joint) and the output
  distribution $p(k \mid t, u)$ they produce.
- **Derive** the RNN-T loss as a sum over monotonic paths in a $T \times (U+1)$ lattice and compute
  it with the forward ($\alpha$) recursion; **verify** it against brute-force enumeration.
- **Quantify** the memory wall of the joint tensor $(B, T, U+1, V)$ and explain how pruned RNN-T,
  stateless predictors and fused kernels get around it.
- **Train** a tiny transducer from scratch on the ToneSpeech toy data and **implement** greedy
  decoding with a per-frame symbol cap.
- **Explain** why the Token-and-Duration Transducer (TDT) decodes faster, and what HAT / ILME change
  for language-model fusion.

## 1. Motivation

The two families seen so far each give up something:

- **CTC** (Lecture 02) is monotonic, streamable and cheap, but assumes outputs at different frames
  are *conditionally independent* given the audio. It cannot learn "after `q` comes `u`" except
  through the encoder.
- **AED** (Lecture 04) conditions on the full label history, but its soft attention is not
  monotonic, it hallucinates, and it needs the whole utterance (or awkward windowing) to decode.

The **transducer** (Graves, 2012) keeps CTC's monotonic, frame-synchronous lattice and adds a small
autoregressive **predictor** over the labels emitted so far. The result is streamable, conditions
on history, and cannot hallucinate text unrelated to the frames it walks through. That is why
transducers are the default for on-device and streaming ASR (He et al., 2019), and why NVIDIA's
Parakeet-TDT models sit at the top of throughput rankings (see `configs/models.yaml`, which notes
RTFx in the thousands on the Open ASR Leaderboard).

## 2. The model

```mermaid
flowchart LR
    X[audio features] --> ENC[Encoder<br/>Conformer, FastConformer...] --> F["f_t (per frame)"]
    Y["previous labels y_1..y_u"] --> PRED[Predictor<br/>LSTM or stateless embedding] --> G["g_u (per label state)"]
    F --> J["Joint: W_out · tanh(W_f f_t + W_g g_u)"]
    G --> J
    J --> P["p(k | t, u), k ∈ {blank} ∪ vocabulary"]
```

- **Encoder** $f_t$, $t = 0 \ldots T-1$: the acoustic model (Lecture 03).
- **Predictor** $g_u = \mathrm{Pred}(y_{\le u})$, $u = 0 \ldots U$: a small language model over the
  labels so far ($g_0$ comes from a start symbol, usually the blank id). Classic RNN-T uses an LSTM;
  **stateless** predictors (Ghodsi et al., 2020) use only the last one or two labels, which is
  nearly as accurate and much simpler to batch and cache.
- **Joint**: combine every frame with every label state,
  $z_{t,u} = W_\text{out}\tanh(W_f f_t + W_g g_u)$, then $p(k \mid t, u) = \mathrm{softmax}(z_{t,u})_k$.

During training the joint is evaluated on the full grid: a tensor of shape $(B, T, U+1, V)$. Keep
that shape in mind; §5 is about it.

## 3. The lattice

A path starts at $(t, u) = (0, 0)$. At node $(t, u)$ it can

- emit **blank** with probability $p(\varnothing \mid t, u)$ and move to $(t+1, u)$ (consume a frame), or
- emit the **next label** $y_{u+1}$ with probability $p(y_{u+1} \mid t, u)$ and move to $(t, u+1)$
  (stay on the frame; several labels per frame are allowed),

and must finish with a blank from $(T-1, U)$. Every path has exactly $T$ blanks and $U$ labels, so
there are $\binom{T+U-1}{U}$ paths (the last move is fixed).

```
 u=3  ·──►·──►·──►·──► end        ──►  blank: t → t+1
      ▲    ▲    ▲    ▲             ▲   label y_{u+1}: u → u+1
 u=2  ·──►·──►·──►·
      ▲    ▲    ▲    ▲
 u=1  ·──►·──►·──►·
      ▲    ▲    ▲    ▲
 u=0  ·──►·──►·──►·
     t=0  t=1  t=2  t=3
```

Compare with CTC: CTC's lattice is over (time, position in the blank-extended label sequence) and
each frame emits exactly one symbol; in RNN-T a frame can emit zero, one or several labels, and
the probability of each move depends on the label history through $g_u$.

## 4. The loss: forward recursion

$$
p(y \mid x) = \sum_{\text{paths } \pi} \prod_{(t,u,k) \in \pi} p(k \mid t, u).
$$

With $\alpha(t, u)$ = log-probability of all partial paths reaching $(t, u)$, $\alpha(0,0) = 0$:

$$
\alpha(t, u) = \operatorname{logaddexp}\Big(\alpha(t-1, u) + \log p(\varnothing \mid t-1, u),\;
\alpha(t, u-1) + \log p(y_u \mid t, u-1)\Big),
$$

$$
\mathcal{L} = -\log p(y \mid x) = -\big(\alpha(T-1, U) + \log p(\varnothing \mid T-1, U)\big).
$$

Cost: $O(T \cdot U)$ per utterance after the joint has been computed. A backward recursion $\beta$
gives the gradient; with autograd we get it for free, and it has a nice meaning: the gradient of
$\log p(y \mid x)$ with respect to $\log p(k \mid t, u)$ is the **posterior probability that the
alignment uses that arc**. The notebook plots this occupancy, which is exactly the signal pruned
RNN-T uses.

### 4.1 Code walkthrough: `rnnt_loss_single`

```python
# src/modern_asr/losses/rnnt.py
def rnnt_loss_single(log_probs: torch.Tensor, target: torch.Tensor, blank: int = 0) -> torch.Tensor:
    """log_probs: (T, U+1, V) log-softmax of the joint; target: (U,). Returns -log p(y|x)."""
    T, U1, _ = log_probs.shape
    U = U1 - 1
    if target.shape[0] != U:
        raise ValueError(f"lattice has U={U} but target has {target.shape[0]} labels")
    # alpha as a Python grid of 0-d tensors keeps autograd simple and the recursion readable
    alpha: list[list[torch.Tensor]] = [[log_probs.new_zeros(())] * U1 for _ in range(T)]
    for t in range(T):
        for u in range(U1):
            if t == 0 and u == 0:
                continue
            terms = []
            if t > 0:
                terms.append(alpha[t - 1][u] + log_probs[t - 1, u, blank])
            if u > 0:
                terms.append(alpha[t][u - 1] + log_probs[t, u - 1, target[u - 1]])
            alpha[t][u] = torch.logsumexp(torch.stack(terms), dim=0)
    return -(alpha[T - 1][U] + log_probs[T - 1, U, blank])
```

- The two `terms` are the two incoming arcs of node $(t, u)$: a blank from the left, a label from
  below. Nodes on the bottom row ($u = 0$) only have the blank arc, nodes in the first column
  ($t = 0$) only the label arc.
- Note the indices: the label arc into $(t, u)$ is scored at $(t, u-1)$ with label `target[u-1]`
  ($y_u$ in 1-based math notation).
- Readability over speed: $T \cdot (U+1)$ tiny autograd ops. Fine for tests and the occupancy plot;
  far too slow for training.

### 4.2 Code walkthrough: the brute-force twin

```python
# src/modern_asr/losses/rnnt.py
    # T + U moves; the last one must be blank, so choose positions of the U labels among the first T+U-1
    for label_pos in combinations(range(T + U - 1), U):
        positions = set(label_pos)
        t = u = 0
        score = log_probs.new_zeros(())
        for i in range(T + U):
            if i in positions:
                score = score + log_probs[t, u, target[u]]
                u += 1
            else:
                score = score + log_probs[t, u, blank]
                t += 1
        path_scores.append(score)
    return -torch.logsumexp(torch.stack(path_scores), dim=0)
```

Enumerating $\binom{T+U-1}{U}$ paths is exponential, but it is an *independent* implementation
of the definition, so `tests/test_rnnt.py` asserts DP == brute force for several $(T, U)$, and
DP == `torchaudio.functional.rnnt_loss` when torchaudio is installed (that function takes raw
logits and applies the log-softmax itself, hence the `log_softmax(-1)` on our side of the test).

### 4.3 A fast loss for the lab: one loop over $u$

For the lab we need something fast enough to train. Fix $u$: along time, the recursion is a
linear recurrence in log-space,

$$
\alpha(t, u) = B_u(t) + \operatorname{logcumsumexp}_{t' \le t}\Big(\alpha(t', u-1) + \log p(y_u \mid t', u-1) - B_u(t')\Big),
\quad B_u(t) = \sum_{k < t} \log p(\varnothing \mid k, u),
$$

so one `torch.logcumsumexp` per label position, vectorized over batch and time, replaces the
inner loop. The notebook implements it (`rnnt_loss_scan`) and checks it against
`rnnt_loss_single`. (Exercise 1 asks for the other classic vectorization, along anti-diagonals.)

## 5. The memory wall

The joint output for a batch is $B \cdot T \cdot (U+1) \cdot V$ numbers, plus the same again for its
gradient. With fp32:

| $B$ | $T$ | $U$ | $V$ | joint logits | note |
|---|---|---|---|---|---|
| 1 | 500 | 100 | 1024 | 207 MB | the example in the `rnnt.py` docstring (51M floats) |
| 32 | 750 | 150 | 1024 | 14.8 GB | 30 s at 40 ms frames, BPE targets |
| 32 | 375 | 150 | 1024 | 7.4 GB | same audio at 80 ms frames (FastConformer) |
| 32 | 750 | 5 (pruned) | 1024 | 0.49 GB | pruned RNN-T with a band of 5 label states per frame |

CTC on the same batch needs $B \cdot T \cdot V$: a factor $U+1$ less. The fixes, roughly in
historical order:

1. **Fused loss kernels** (warp-transducer, torchaudio, NeMo, k2): compute log-softmax, loss and
   gradient in place, never storing separate copies.
2. **Function merging / per-utterance joints**: evaluate the joint without padding to the batch
   maximum, or in slices, trading compute for memory.
3. **Lower frame rate** (Lecture 03): 8x subsampling halves $T$ compared with 4x.
4. **Pruned RNN-T** (Kuang et al., 2022), next section.
5. **Stateless predictors**: do not reduce the joint, but make the predictor trivially cheap and
   cacheable.

## 6. Pruned RNN-T

Observation: after a little training, almost all posterior mass sits in a **narrow band** of
the lattice (for each frame, only a few label positions are plausible). Pruned RNN-T exploits it
in two passes:

1. **Simple joint**: $z^\text{simple}_{t,u} = a_t + l_u$ (encoder and predictor projected to $V$
   and *added*, no nonlinearity). Its normalizer $\sum_k e^{a_{t,k} + l_{u,k}}$ is a matrix product
   of $e^{a}$ and $e^{l}$, so the simple loss is computed **without** materializing $(T, U+1, V)$.
2. **Choose a band**: from the simple loss's gradients (the arc occupancies), pick for each $t$ a
   window of $S$ consecutive $u$ values (k2 calls it `s_range`; icefall recipes use small values such
   as 5).
3. **Full joint only in the band**: evaluate the real nonlinear joint on $(B, T, S, V)$ and compute
   the RNN-T loss restricted to those nodes.

Train on a weighted sum of the simple and pruned losses (the simple loss keeps the band sensible
early in training). Memory goes from $O(BTUV)$ to $O(BTSV)$, which is what makes large vocabularies
and long utterances feasible on one GPU. k2 provides `rnnt_loss_simple` / `rnnt_loss_smoothed`,
`get_rnnt_prune_ranges`, `do_rnnt_pruning` and `rnnt_loss_pruned`; icefall's "pruned transducer
stateless" recipes put it together with a stateless predictor and a Zipformer encoder.

## 7. Decoding

### 7.1 Greedy

```
t, u, emitted = 0, 0, []
g = Pred(<start>)
while t < T:
    for _ in range(max_symbols_per_frame):
        k = argmax_k joint(f_t, g)
        if k == blank: break
        emitted.append(k); g = Pred(emitted)       # one predictor step per emitted label
    t += 1                                           # blank (or the cap) advances time
```

Cost: about $T + U$ joint evaluations and $U$ predictor steps. The `max_symbols_per_frame` cap
protects against a pathological model that never emits blank (an infinite loop at one frame).

### 7.2 Beam search

Graves' original beam search lets hypotheses emit any number of labels per frame and merges
prefixes; practical variants restrict it (e.g. at most one label per frame per beam step, as in
icefall's "modified beam search") so it batches well. Shallow fusion with an external LM and
contextual biasing work as for CTC (Lecture 06), with one twist: the predictor is already an
internal LM (§9).

## 8. TDT: Token-and-Duration Transducer

Most frames of speech emit blank. Greedy RNN-T still spends one joint call per frame to say so.
**TDT** (Xu et al., 2023) gives the joint a second head that predicts a **duration** $d$ from a
small set $\mathcal{D}$ (for example $\{0, 1, 2, 3, 4\}$) alongside the token:

$$
p(k, d \mid t, u) = p_T(k \mid t, u) \cdot p_D(d \mid t, u).
$$

Arcs in the lattice: a label $y_{u+1}$ with duration $d$ goes from $(t, u)$ to $(t+d, u+1)$; a
blank with duration $d \ge 1$ goes to $(t+d, u)$. The forward recursion sums over the incoming
arcs of every allowed duration. At inference, **one** joint call can skip several frames, and a
label can also carry a duration. The paper reports "up to 2.82X faster inference than
conventional Transducers" for speech recognition with better accuracy (Xu et al., 2023, abstract).
Combined with an 8x FastConformer encoder, this is the recipe of the Parakeet-TDT models.

Why the duration set must include 0: a label with $d \ge 1$ moves time forward, so emitting two
labels on the same frame requires the first one to have duration 0. Blank with duration 0 is not
allowed (it would not move anywhere).

## 9. HAT and ILME: the internal language model

The predictor plus joint learns label statistics of the training transcripts: an **internal LM**
(ILM). When you add an external LM by shallow fusion, $\log p_\text{AM} + \lambda \log p_\text{LM}$,
the training-domain prior is counted twice, which hurts most when the target domain differs.

- **ILME** (Meng et al., 2021): estimate the internal LM by running the joint *without* the acoustic
  contribution (encoder input removed), and subtract it during fusion:
  $\log p_\text{AM}(y \mid x) - \mu \log p_\text{ILM}(y) + \lambda \log p_\text{LM}(y)$.
- **HAT** (Variani et al., 2020): factorize the output into a blank probability $b_{t,u}$ (a
  sigmoid) and a label distribution (a softmax), $p(\varnothing) = b$,
  $p(k) = (1-b)\,\mathrm{softmax}(\cdot)_k$. Separating "when to emit" from "what to emit" makes the
  internal LM well defined and easy to estimate.

Lecture 06 uses these ideas for LM fusion and biasing.

## 10. Lab

The notebook [`notebooks/05_transducers.ipynb`](../../notebooks/05_transducers.ipynb) runs on CPU in
a few minutes (about 1 minute on a recent laptop CPU in our test), no downloads:

1. **Lattice**: draw the $T \times (U+1)$ grid with one alignment path; count paths.
2. **Loss parity**: `rnnt_loss_single` vs `rnnt_loss_bruteforce` vs `torchaudio.functional.rnnt_loss`
   (skipped if torchaudio or the function is missing) on random lattices.
3. **A fast loss**: `rnnt_loss_scan` (§4.3), checked against `rnnt_loss_single`, and timed.
4. **Memory table** for $(B, T, U, V)$, full vs pruned.
5. **Tiny transducer**: `Subsampling4x` + 2 `ConformerBlock`s from `models/conformer.py`, a
   stateless embedding predictor and a joint; trained on ToneSpeech with `rnnt_loss_scan`.
6. **Greedy decoding** with `max_symbols_per_frame`, symbol error rate on 64 held-out utterances,
   next to a CTC model trained with the same budget (`train_toy_ctc`). In our CPU test run
   (seed 0, 400 steps, about 15 s of training) CTC reached 0% and RNN-T about 8% symbol error,
   almost all of it dropped *repeated* symbols (`g f a a e` → `g f a e`); the notebook splits the
   errors so you can check your own run, and discusses why. Results vary by seed and hardware.
7. **Occupancy**: autograd through `rnnt_loss_single` gives the arc posteriors; plot them and
   measure how much mass a band of $S$ label states keeps (the pruned RNN-T premise).
8. **TDT intuition**: count joint calls of greedy RNN-T vs an idealized duration model on the same
   alignments.
9. *(Optional, off by default)*: Parakeet-TDT through NeMo on a GPU runtime. NeMo is a heavy install
   (several minutes, many dependencies); the cell explains how to enable it.

Equivalent commands:

```bash
pytest tests/test_rnnt.py -v       # DP == brute-force enumeration; == torchaudio if installed
masr bench -m parakeet-tdt-0.6b-v3 -d librispeech-test-clean --limit 200   # needs [nemo] + GPU
```

## 11. Common pitfalls

- **Log-probs vs logits.** `torchaudio.functional.rnnt_loss` expects *logits* and applies
  log-softmax internally by default; our functions expect log-probs. Passing log-probs to a
  function that normalizes again is harmless; passing logits to one that does not is silently
  wrong. Check against `rnnt_loss_single` on one example.
- **Off-by-one in the predictor input.** The predictor sees $(\varnothing, y_1, \ldots, y_U)$
  ($U+1$ states), not $(y_1, \ldots, y_U)$. Symptom: a shape mismatch, or worse, a model that
  "predicts" the label it was given.
- **Wrong lengths.** Use encoder output lengths after subsampling for $T$, and true target lengths
  for $U$; reading padded nodes gives a wrong loss that still decreases.
- **dtype and blank index.** torchaudio wants `int32` targets/lengths and a blank index that matches
  your vocabulary (often 0, NeMo uses the *last* index).
- **Repeated labels.** After emitting `a`, the joint must decide "second `a`" vs "still the first
  `a`" from the encoder alone, because the predictor state is the same. Undertrained transducers
  tend to drop repeats; check error rates on references with adjacent repeated tokens.
- **Greedy decoding without a symbol cap** can loop forever on an untrained or diverged model.
- **Memory blow-up from padding.** Batches sorted by length waste far less joint memory than random
  batches: $T_\text{max}$ and $U_\text{max}$ set the tensor size for everyone.
- **Double-counting LMs.** Shallow fusion on a transducer without ILME/HAT often helps less than
  expected, or hurts on out-of-domain data.

## 12. Exercises

1. ★★ Vectorize `rnnt_loss_single` along anti-diagonals ($t + u$ = const) and time it against the
   original and against the notebook's `rnnt_loss_scan`.
   <details><summary>Hint</summary>Both predecessors of $(t,u)$, namely $(t-1,u)$ and $(t,u-1)$, lie on
   diagonal $d-1$. Keep $\alpha$ for one diagonal as a vector indexed by $u$, shift it by one for
   the label arc, and mask nodes outside the grid with a large negative number.</details>
2. ★ Write greedy RNN-T decoding for a random joint; add a `max_symbols_per_frame` cap and show
   what happens without it when blank has tiny probability.
3. ★ Explain from the lattice why TDT can't emit two labels on the same frame without duration 0.
4. ★★ Replace the stateless embedding predictor in the notebook by a 1-layer LSTM. Does the toy
   care? (ToneSpeech symbols are random, so there is little history to exploit; think about what
   kind of data would make the LSTM matter.)
5. ★★ Implement the simple (additive) joint and its loss without materializing $(T, U+1, V)$, using
   $\log \sum_k e^{a_{t,k} + l_{u,k}} = \log (e^{a} {e^{l}}^\top)_{t,u}$ (subtract row maxima first for
   stability).
6. ★★★ Implement the TDT loss for durations $\{0, 1, 2\}$ on top of `rnnt_loss_single`'s structure
   and verify it by brute-force enumeration of all paths for tiny $T, U$.

## 13. Check your understanding

1. What does the predictor add compared with CTC?
2. How many alignment paths does a $T = 4$, $U = 2$ lattice have?
3. Why is the RNN-T joint tensor so much larger than CTC's output, and by what factor?
4. What does the gradient of $\log p(y \mid x)$ with respect to $\log p(k \mid t, u)$ represent?
5. Why does TDT speed up inference more than training?
6. Why should you subtract an internal-LM score when fusing an external LM into a transducer?

<details><summary>Answers</summary>

1. Conditioning on previously emitted labels (a learned label LM), removing CTC's conditional
   independence while keeping a monotonic, frame-synchronous lattice.
2. $\binom{T+U-1}{U} = \binom{5}{2} = 10$.
3. It has one distribution per (frame, label-state) pair instead of per frame: $(B, T, U+1, V)$ vs
   $(B, T, V)$, a factor of $U + 1$.
4. The posterior probability that the alignment uses the arc $(t, u, k)$, i.e. the expected arc
   occupancy under the model.
5. Training still evaluates the joint on all frames (the recursion needs all nodes); at inference a
   predicted duration lets the decoder skip frames, so the number of sequential joint calls drops.
6. The model's own predictor/joint already encodes the training-text prior; adding an external LM
   counts language knowledge twice and biases towards the training domain.

</details>

## 14. Further reading

- ⭐ Graves, A. (2012). *Sequence Transduction with Recurrent Neural Networks*. ICML 2012 Workshop
  on Representation Learning. [arXiv:1211.3711](https://arxiv.org/abs/1211.3711)
- ⭐ Xu, H., Jia, F., Majumdar, S., Huang, H., Watanabe, S., Ginsburg, B. (2023). *Efficient Sequence
  Transduction by Jointly Predicting Tokens and Durations*. ICML 2023.
  [arXiv:2304.06795](https://arxiv.org/abs/2304.06795)
- Kuang, F., Guo, L., Kang, W., Lin, L., Luo, M., Yao, Z., Povey, D. (2022). *Pruned RNN-T for fast,
  memory-efficient ASR training*. [arXiv:2206.13236](https://arxiv.org/abs/2206.13236)
- Graves, A., Mohamed, A., Hinton, G. (2013). *Speech Recognition with Deep Recurrent Neural
  Networks*. ICASSP 2013. [arXiv:1303.5778](https://arxiv.org/abs/1303.5778)
- He, Y. et al. (2019). *Streaming End-to-end Speech Recognition for Mobile Devices*. ICASSP 2019.
  [arXiv:1811.06621](https://arxiv.org/abs/1811.06621)
- Ghodsi, M. et al. (2020). *RNN-Transducer with Stateless Prediction Network*. ICASSP 2020.
- Variani, E., Rybach, D., Allauzen, C., Riley, M. (2020). *Hybrid Autoregressive Transducer (HAT)*.
  ICASSP 2020. [arXiv:2003.07705](https://arxiv.org/abs/2003.07705)
- Meng, Z. et al. (2021). *Internal Language Model Estimation for Domain-Adaptive End-to-End Speech
  Recognition*. SLT 2021. [arXiv:2011.01991](https://arxiv.org/abs/2011.01991)
- Rekesh, D. et al. (2023). *Fast Conformer with Linearly Scalable Attention for Efficient Speech
  Recognition*. ASRU 2023. [arXiv:2305.05084](https://arxiv.org/abs/2305.05084)
- Code: [k2](https://github.com/k2-fsa/k2) (pruned loss), [icefall](https://github.com/k2-fsa/icefall)
  (recipes), [NeMo](https://github.com/NVIDIA/NeMo) (TDT, Parakeet),
  [`torchaudio.functional.rnnt_loss`](https://docs.pytorch.org/audio/stable/generated/torchaudio.functional.rnnt_loss.html)
  (marked deprecated in the 2.8/2.9 docs; check your version).

## Vietnamese corner

- **No Parakeet for Vietnamese (yet).** `parakeet-tdt-0.6b-v3` covers 25 European languages
  (`configs/models.yaml`). For Vietnamese transducers, the practical route today is a Zipformer
  transducer from the k2/icefall/sherpa-onnx ecosystem (Lecture 15), or fine-tuning a FastConformer
  TDT yourself (Lecture 12).
- **Token units.** Syllable-level or BPE vocabularies keep $U$ small, which matters twice for
  transducers: the joint tensor scales with $U$, and greedy decoding costs $T + U$ steps. A
  character vocabulary with tone marks as separate symbols makes $U$ several times larger.
- **The internal LM learns the training text**: Vietnamese ASR corpora are small and often
  domain-specific (read speech, news), so ILME-style correction matters when you fuse a large
  general-domain Vietnamese LM.

← [Lecture 04](../04_aed_whisper/README.md) · [Course index](../README.md) · [Lecture 06](../06_decoding_lm/README.md) →
