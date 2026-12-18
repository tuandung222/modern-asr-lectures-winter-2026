# Lecture 03 · Encoders: Transformer → Conformer → FastConformer / Zipformer 🧪

> **Level** intermediate · **Time** ~3 h (reading + lab) ·
> **Prerequisites** Lecture 01, 02 · **Runtime** CPU · _Last updated: 2026-12-18 22:50 (GMT+7)_

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/03_encoders.ipynb)

**Code:** [`models/conformer.py`](../../src/modern_asr/models/conformer.py) ·
[`labs/toy_ctc.py`](../../src/modern_asr/labs/toy_ctc.py) · **Tests:** `tests/test_models.py`

## Learning objectives
- **Compute** the frame rate and sequence length an encoder produces from a given subsampling
  scheme, and check the CTC length constraint $T' \ge U$.
- **Explain** each sub-module of a Conformer block (macaron FFN, MHSA, convolution module) and
  count its parameters and FLOPs.
- **Compare** Transformer, Conformer, FastConformer, Zipformer and the Whisper encoder by what each
  changes and why.
- **Implement** streaming-style training with chunked attention masks and causal convolutions,
  and **prove** numerically that outputs never depend on future audio.
- **Measure** how attention cost grows with sequence length, and when it actually dominates.

## 1. Motivation

Lecture 02 trained a CTC model on top of "some encoder" and treated it as a black box. In practice
the encoder is where almost all of the parameters and compute of a modern ASR system live: a
Parakeet, Canary or Whisper model is a large encoder plus a comparatively small output head or
decoder. The encoder has to solve three problems at once:

1. **Too many frames.** Log-mel features arrive at 100 frames/s (10 ms hop, Lecture 01). Self-attention
   costs $O(T^2)$; a 20-minute recording is 120,000 frames. We must shorten the sequence first.
2. **Two kinds of structure.** Speech has *local* structure (formant transitions, a few tens of ms)
   and *global* structure (speaker, channel, words that disambiguate each other seconds apart).
   Convolutions are good at the first, attention at the second.
3. **Latency.** A bidirectional encoder needs the whole utterance before producing anything. A
   streaming encoder must commit to outputs while audio is still arriving, so it may not look at
   the future, or only a bounded amount.

This lecture walks through the answers the field converged on, using the small, readable
Conformer in this repo as the reference implementation.

```mermaid
flowchart LR
    A[waveform 16 kHz] --> B[log-mel<br/>100 frames/s]
    B --> C[conv subsampling<br/>4x → 25 frames/s<br/>8x → 12.5 frames/s]
    C --> D[+ positions]
    D --> E[N × encoder block<br/>Transformer / Conformer / ...]
    E --> F[head: CTC, transducer joint,<br/>or cross-attention for a decoder]
```

## 2. Subsampling and frame rates

### 2.1 Why subsample

After subsampling by a factor $R$, the encoder sees $T' \approx T/R$ frames. Attention cost drops
by $R^2$, every other layer by $R$. The price: the output frame rate also bounds what the head can
emit.

- **CTC** needs $T' \ge U + (\text{number of repeated adjacent labels})$ (Lecture 02). With 80 ms
  frames (12.5 frames/s), character-level English (often more than 12 characters per second) would
  violate this; subword (BPE) or syllable tokens do not. This is one reason 8x encoders use BPE
  vocabularies.
- **Transducers** (Lecture 05) can emit several labels per frame, so they are less constrained,
  but every extra label still costs a decoder step.
- **Attention decoders** (Lecture 04) have no such constraint; they cross-attend to all frames.

| Scheme | Output frame | Frames per second | Used by |
|---|---|---|---|
| none | 10 ms | 100 | (features only) |
| 2x conv | 20 ms | 50 | Whisper encoder (3000 mel frames → 1500 positions) |
| 4x conv | 40 ms | 25 | classic Conformer, this repo |
| 8x depthwise-separable conv | 80 ms | 12.5 | FastConformer (Parakeet, Canary) |
| multi-rate | 50 → 6.25 → 25 Hz inside the stack | output 25 | Zipformer |

### 2.2 Code walkthrough: `Subsampling4x`

```python
# src/modern_asr/models/conformer.py
class Subsampling4x(nn.Module):
    """Two stride-2 Conv2d layers: 10 ms frames -> 40 ms frames. Lengths: L -> ((L-3)//2+1 -3)//2+1."""

    def __init__(self, n_mels: int, d_model: int, channels: int = 64):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, channels, 3, stride=2), nn.SiLU(),
            nn.Conv2d(channels, channels, 3, stride=2), nn.SiLU(),
        )  # fmt: skip
        f = ((n_mels - 3) // 2 + 1 - 3) // 2 + 1
        self.out = nn.Linear(channels * f, d_model)

    @staticmethod
    def out_lengths(lengths: torch.Tensor) -> torch.Tensor:
        for _ in range(2):
            lengths = torch.div(lengths - 3, 2, rounding_mode="floor") + 1
        return lengths
```

- The mel spectrogram is treated as a one-channel image `(B, 1, T, n_mels)`. Each `Conv2d` with
  kernel 3, stride 2 and no padding maps a length $L$ to $\lfloor (L-3)/2 \rfloor + 1$, along *both*
  time and frequency.
- After two layers, the frequency axis has shrunk from `n_mels` to `f`, and the `channels × f`
  values of each frame are flattened and projected to `d_model` by `self.out`.
- `out_lengths` applies the same formula to the true lengths of padded utterances, so the model
  knows which output frames are padding. Getting this wrong silently corrupts CTC training (the loss
  would score padding frames as speech).
- Without padding, output frame $t'$ depends on input frames $4t' \ldots 4t'+6$: a small, fixed
  look-ahead of 60 ms that even "causal" models built on this front end have.

Example: 10 s of audio = 1000 mel frames → $\lfloor 997/2 \rfloor + 1 = 499$ → $\lfloor 496/2 \rfloor + 1 = 249$
encoder frames, i.e. 24.9 frames/s. The notebook prints these shapes.

## 3. From the Transformer block to the Conformer block

### 3.1 The Transformer encoder block

A pre-norm Transformer block (Vaswani et al., 2017) is two residual sub-layers:

$$
x \leftarrow x + \mathrm{MHSA}(\mathrm{LN}(x)), \qquad x \leftarrow x + \mathrm{FFN}(\mathrm{LN}(x)).
$$

Multi-head self-attention with $h$ heads of size $d_h = d/h$:

$$
\mathrm{Attn}(Q,K,V) = \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_h}} + M\right) V,
$$

where $M$ is a mask with $-\infty$ at blocked positions (padding, or the future in streaming). The
Whisper encoder is exactly this block stacked 4 (tiny) to 32 (large) times, on a fixed 30-second
window.

Attention sees everything, but it has no built-in notion of locality: it must *learn* that frame
$t$ and $t+1$ are related, and it does so with $O(T^2)$ work.

### 3.2 The Conformer block (Gulati et al., 2020)

The Conformer adds a convolution module and splits the FFN in two ("macaron" style, after
Macaron-Net), each with a half-step residual:

$$
\begin{aligned}
x &\leftarrow x + \tfrac12\,\mathrm{FFN}_1(x) \\
x &\leftarrow x + \mathrm{MHSA}(\mathrm{LN}(x)) \\
x &\leftarrow x + \mathrm{Conv}(x) \\
x &\leftarrow x + \tfrac12\,\mathrm{FFN}_2(x) \\
x &\leftarrow \mathrm{LN}(x)
\end{aligned}
$$

```mermaid
flowchart TB
    i[x] --> f1["½ FFN (LN → Linear 4d → SiLU → Linear d)"]
    f1 --> a["MHSA (LN → multi-head attention)"]
    a --> c["Conv module (LN → pointwise 2d → GLU → depthwise k → norm → SiLU → pointwise)"]
    c --> f2["½ FFN"]
    f2 --> n[LayerNorm] --> o[out]
```

The convolution module is the key addition: a **depthwise** 1-D convolution (one filter per
channel; kernel 15 in this repo, 32 in the paper) gives every frame a cheap,
explicit local receptive field. Attention handles the long range. The paper reports 2.1% / 4.3%
WER on LibriSpeech test-clean / test-other without a language model and 1.9% / 3.9% with one, and
2.7% / 6.3% for a 10M-parameter model (Gulati et al., 2020, abstract).

Differences between this repo and the paper (all listed in the module docstring): absolute
sinusoidal positions instead of relative positional encoding; LayerNorm instead of BatchNorm in the
conv module; 4x subsampling.

### 3.3 Code walkthrough: `ConvModule` and `ConformerBlock`

```python
# src/modern_asr/models/conformer.py  (ConvModule)
        self.pad = (kernel - 1, 0) if causal else ((kernel - 1) // 2, (kernel - 1) // 2)
        self.dw = nn.Conv1d(d, d, kernel, groups=d)
        ...
    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor | None) -> torch.Tensor:
        y = self.norm(x)
        if pad_mask is not None:
            y = y.masked_fill(pad_mask[..., None], 0.0)
        y = nn.functional.glu(self.pw1(y.transpose(1, 2)), dim=1)
        y = self.dw(nn.functional.pad(y, self.pad))
        y = nn.functional.silu(self.dw_norm(y.transpose(1, 2))).transpose(1, 2)
        return self.drop(self.pw2(y).transpose(1, 2))
```

- `pw1` is a pointwise (kernel 1) conv to `2d` channels; `glu` splits them in halves $a, b$ and
  returns $a \odot \sigma(b)$, back to `d` channels: a learned gate.
- `groups=d` makes `dw` depthwise: `d × kernel` weights instead of `d² × kernel`.
- **Padding decides causality.** Symmetric padding `(k-1)/2` on each side lets frame $t$ see
  $t \pm 7$. Causal padding `(k-1, 0)` puts all the padding on the left, so frame $t$ sees only
  $t-14 \ldots t$. This one line is what makes the conv module streamable.
- Padding frames are zeroed before the convolution so they cannot leak into real frames at the
  end of a short utterance in a batch.

```python
# src/modern_asr/models/conformer.py  (ConformerBlock.forward)
    def forward(self, x, pad_mask=None, attn_mask=None):
        x = x + 0.5 * self.ff1(x)
        y = self.attn_norm(x)
        y, _ = self.attn(
            y, y, y, key_padding_mask=pad_mask, attn_mask=attn_mask, need_weights=False
        )
        x = x + self.attn_drop(y)
        x = x + self.conv(x, pad_mask)
        x = x + 0.5 * self.ff2(x)
        return self.out_norm(x)
```

Two masks reach the attention: `key_padding_mask` (B, T) hides padding keys, `attn_mask` (T, T)
hides future chunks in streaming mode. In PyTorch's `nn.MultiheadAttention`, a boolean `True`
means "not allowed", which is why `chunk_attention_mask` returns the *blocked* positions.

### 3.4 Parameters and FLOPs per block

With model width $d$, FFN expansion 4 and kernel $k$ (biases and norms ignored):

| Sub-module | Parameters | MACs per frame | Notes |
|---|---|---|---|
| FFN (each of 2) | $8d^2$ | $8d^2$ | the two FFNs hold most of the weights |
| MHSA projections | $4d^2$ | $4d^2$ | $Q, K, V$, output |
| MHSA scores + weighted sum | 0 | $2Td$ | the only term that grows with $T$ |
| Conv module | $3d^2 + kd$ | $3d^2 + kd$ | pointwise $2d^2 + d^2$, depthwise $kd$ |

Total per frame ≈ $23d^2 + 2Td$. The quadratic attention term exceeds the rest only when
$2Td > 23d^2$, i.e. $T > 11.5\,d$. For $d = 512$ that is about 5,900 frames, roughly 4 minutes of
audio at 40 ms. So for typical utterances (< 30 s) the **FFNs, not attention, dominate FLOPs**.
Attention becomes the bottleneck for long-form audio, and its $h \cdot T^2$ score matrix is a
*memory* problem much earlier. The notebook measures both.

## 4. Positional information

Attention is permutation-invariant; positions must be injected.

- **Absolute sinusoidal** (Vaswani et al., 2017): add $\mathrm{PE}(t, 2i) = \sin(t / 10000^{2i/d})$,
  $\mathrm{PE}(t, 2i+1) = \cos(\cdot)$ to the input. Used by this repo and by the Whisper encoder.
  Simple, but the model must generalize to lengths it was not trained on.
- **Relative** (Shaw et al., 2018; Transformer-XL, Dai et al., 2019): attention logits get a
  term that depends on $t - s$ only. The Conformer paper uses the Transformer-XL scheme. Relative
  positions suit speech: what matters is "50 ms earlier", not "frame 1,234".
- **Rotary (RoPE)** (Su et al., 2021): rotate $Q$ and $K$ by position-dependent angles so their
  dot product depends on relative offset; cheap and compatible with fused attention kernels.
- **Convolutions as positions**: the conv module (and the subsampling convs) already give each
  frame a sense of its neighborhood, which is one reason Conformers are fairly robust to the choice.

```python
# src/modern_asr/models/conformer.py
def sinusoidal_positions(T: int, d: int, device=None) -> torch.Tensor:
    pos = torch.arange(T, device=device, dtype=torch.float32)[:, None]
    div = torch.exp(
        torch.arange(0, d, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / d)
    )
    pe = torch.zeros(T, d, device=device)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
    return pe
```

## 5. Beyond Conformer: FastConformer, Zipformer and friends

| Encoder | Key changes vs Conformer | Why |
|---|---|---|
| **FastConformer** (Rekesh et al., 2023) | 8x subsampling with depthwise-separable convs; smaller conv kernel; optional limited-context attention + global token | the abstract reports 2.8x faster than Conformer; limited context targets long-form audio "up to 11 hours" |
| **Zipformer** (Yao et al., 2024) | U-Net-like stacks at 50, 25, 12.5, 6.25, 12.5, 25 Hz; attention weights computed once and reused by several modules; BiasNorm; SwooshR/SwooshL; ScaledAdam optimizer | middle stacks run on few frames, so deep layers are cheap; strong accuracy per FLOP, widely deployed through k2/icefall and sherpa-onnx |
| **Squeezeformer** (Kim et al., 2022) | temporal U-Net (downsample in the middle, upsample at the end), simplified block | same idea as Zipformer: not every layer needs full frame rate |
| **Branchformer / E-Branchformer** (Peng et al., 2022; Kim et al., 2022) | attention and a gated-MLP branch in *parallel*, then merged | alternative way to mix local and global context |
| **Whisper encoder** (Radford et al., 2023) | plain pre-norm Transformer, 2x conv stem, fixed 30 s input | simplicity and scale; padding everything to 30 s is the price |

Zipformer's formula for BiasNorm, from the paper: $\mathrm{BiasNorm}(x) = \dfrac{x}{\mathrm{RMS}[x - b]} \cdot \exp(\gamma)$,
with a learned channel-wise bias $b$ and scalar $\gamma$. Unlike LayerNorm it does not subtract the
mean, so the vector norm can still carry information (the authors argue LayerNorm otherwise loses
length information).

The general lesson: **spend compute where the information is**. Frame rate is the biggest lever
(FastConformer, Zipformer), then module layout and normalization. In 2026, FastConformer is the
backbone of NVIDIA's Parakeet/Canary/Nemotron ASR families and Zipformer of the k2/sherpa
ecosystem (see [docs/landscape-2026.md](../../docs/landscape-2026.md)).

## 6. Streaming encoders: chunked attention and causal convolution

### 6.1 The idea

A streaming encoder processes audio in **chunks** of $C$ frames. Frame $i$ in chunk
$c = \lfloor i / C \rfloor$ may attend to

- every frame in its own chunk (a bounded look-ahead of at most $C-1$ frames), and
- the previous $L$ chunks ($L = -1$ in the code means all history),

and nothing in later chunks. Training with this mask makes the model behave at training time
exactly as it will at inference time with a cache: **no train/test mismatch**.

The algorithmic latency of a chunked encoder is about one chunk ($C \times$ frame duration) plus
the subsampling look-ahead; with $L \ge 0$, per-frame attention cost and memory are bounded by
$(L+1) \cdot C$ instead of $T$.

### 6.2 Code walkthrough: `chunk_attention_mask`

```python
# src/modern_asr/models/conformer.py
def chunk_attention_mask(T: int, chunk: int, left_chunks: int = -1, device=None) -> torch.Tensor:
    """Boolean mask (T, T), True = *blocked*. Frame i sees its own chunk and `left_chunks` previous
    chunks (-1 = unlimited history). Latency is bounded by the chunk size, not the utterance length."""
    idx = torch.arange(T, device=device) // chunk
    q, k = idx[:, None], idx[None, :]
    allowed = k <= q
    if left_chunks >= 0:
        allowed &= k >= q - left_chunks
    return ~allowed
```

`idx` maps each frame to its chunk number; the comparison of chunk numbers of query `q` and key `k`
by broadcasting builds the whole (T, T) pattern in two lines. For `T=8, chunk=2, left_chunks=0`
(`#` = blocked):

```
query 0  . . # # # # # #
query 1  . . # # # # # #
query 2  # # . . # # # #
query 3  # # . . # # # #
...
```

`ConformerCTC` wires it in:

```python
# src/modern_asr/models/conformer.py  (ConformerCTC)
        causal = chunk_size is not None
        self.blocks = nn.ModuleList(
            ConformerBlock(d_model, heads, kernel, causal, dropout) for _ in range(n_layers)
        )
    ...
        attn_mask = (
            chunk_attention_mask(T, self.chunk_size, self.left_chunks, x.device)
            if self.chunk_size
            else None
        )
```

Setting `chunk_size` switches on *both* the chunk mask and causal convolutions. Both are needed:
a symmetric conv kernel of 15 would leak 7 future frames per layer, i.e. 28 frames (1.1 s) through
4 layers, regardless of the mask.

### 6.3 Why the mask alone is not a streaming implementation

The mask makes outputs *independent* of the future, but the computation is still done on the full
(T, T) matrix: masked entries are computed and then thrown away. A real streaming runtime keeps a
**cache** of keys/values for the left context and of the last $k-1$ conv inputs, and processes one
chunk at a time (cache-aware streaming, Noroozi et al., 2023; dynamic chunk training in WeNet's
U2, Zhang et al., 2020). Lecture 09 builds on this. The test
`test_chunked_model_is_causal_across_chunks` checks the property the cache relies on.

### 6.4 Variants you will meet

- **Dynamic chunk training**: sample the chunk size per batch so one model serves several
  latencies (WeNet U2).
- **Multiple look-aheads**: train with a set of right-context sizes and pick one at inference
  (NVIDIA's cache-aware FastConformer; the Nemotron streaming models in `configs/models.yaml`
  advertise a latency chosen at inference).
- **Look-ahead without chunks**: allow each frame a fixed number of future frames per layer;
  latency then grows with depth, which is why chunking is more common.

## 7. Lab

The notebook [`notebooks/03_encoders.ipynb`](../../notebooks/03_encoders.ipynb) runs on CPU in a few
minutes (no downloads beyond the course package):

1. **Shapes.** Build `ConformerCTC(vocab_size=9, n_mels=80, d_model=144, n_layers=4, heads=4)`,
   trace a padded batch through subsampling, positions, each block, and the head; check
   `Subsampling4x.out_lengths` against the formula and the manual forward against `model(...)`.
2. **Parameters.** Count parameters per sub-module and compare with the $8d^2 / 4d^2 / 3d^2$
   table above.
3. **Positions.** Plot `sinusoidal_positions`.
4. **Masks.** Visualize `chunk_attention_mask` for several `chunk` / `left_chunks` settings.
5. **Causality proof.** Change only the future part of the input and find the first output frame
   that changes, for a full-context and a chunked model. For a 200-frame input changed from frame
   150 and `chunk_size=4`, the first changed output frame should be 36: the first subsampled frame
   whose receptive field reaches frame 150 ($4 \cdot 36 + 6 = 150$), which is also a chunk boundary.
6. **Training.** `train_toy_ctc(chunk_size=None | 4 | 1)` on ToneSpeech and compare symbol error
   rates. In our CPU test run all three reached 0.00% after 300 steps: every tone is identifiable
   from its own frames, and a causal CTC model can emit at the end of the tone. That is the
   lesson: the cost of streaming depends on how much the *data* needs right context, and on real
   speech it shows up as both errors and emission delay (Lecture 09). Exercise 4 designs a toy
   where look-ahead matters.
7. **Cost.** Time one Conformer block as $T$ grows, with and without a chunk mask.

Equivalent CLI:

```bash
masr toy-train --steps 400              # full context
masr toy-train --steps 400 --chunk 4    # streaming-style encoder
pytest tests/test_models.py -k causal   # proves outputs don't depend on future audio
```

## 8. Common pitfalls

- **Forgetting to subsample the lengths.** If `out_len` is not recomputed with the same formula as
  the convs, CTC/transducer losses read padding frames. Symptom: loss fine on equal-length batches,
  bad on mixed lengths.
- **Masking attention but not the convolution.** Symmetric depthwise convs leak future frames.
  Symptom: the causality check fails even though the attention mask looks right.
- **Boolean mask polarity.** In `nn.MultiheadAttention`, `True` = blocked; in
  `F.scaled_dot_product_attention`, a boolean mask with `True` = *allowed*. Mixing them up silently
  inverts the mask. Always test with a "change the future" check.
- **A row with every key masked** (e.g. `left_chunks=0` combined with heavy padding) gives
  `softmax` over all $-\infty$ = NaN. Symptom: NaN loss only for some batches.
- **BatchNorm in streaming models.** Batch statistics differ between training batches and a
  single streaming chunk; this repo uses LayerNorm in the conv module for that reason.
- **Expecting the chunk mask to save compute.** It does not; only a cached chunk-by-chunk
  runtime does.
- **Too aggressive subsampling for the tokenizer.** 8x with character targets can make
  $T' < U$ for fast speech: CTC returns `inf` (or zero with `zero_infinity=True`) and silently ignores
  those utterances.

## 9. Exercises

1. ★ Compute the encoder length and frames per second for 4x and 8x subsampling of a 20-minute
   recording, and the size in bytes of one fp16 attention score matrix (per head) in each case.
   <details><summary>Hint</summary>20 min = 120,000 mel frames → about 30,000 (4x) or 15,000 (8x)
   frames. One score matrix is $T^2 \times 2$ bytes: about 1.8 GB vs 0.45 GB per head per layer,
   which is why long-form encoders use limited-context attention or windowing.</details>
2. ★ Using the table in §3.4, find $T$ at which attention MACs equal the rest of the block for
   $d = 144$ (this repo) and $d = 1280$ (Whisper large). Which regime is Whisper in at 1,500 frames?
   <details><summary>Hint</summary>$T = 11.5\,d$: about 1,660 and 14,700 frames. Whisper's 1,500
   positions are well below 14,700, so its encoder FLOPs are dominated by the projections and FFNs.</details>
3. ★★ Add `left_chunks` to `train_toy_ctc` (it currently passes only `chunk_size`) and measure the
   error rate for `left_chunks ∈ {0, 1, -1}` with `chunk_size=4`.
4. ★★ Make look-ahead matter: write a data generator (e.g. by subclassing `ToneSpeech`) where a
   symbol's identity depends on the *next* tone (say, the label is "up" or "down" depending on
   whether the following tone is higher). Train full-context vs `chunk_size=1` models with your own
   copy of the `train_toy_ctc` loop and compare error rates *and* the frame at which each label is
   emitted (arg-max spikes of the CTC output).
   <details><summary>Hint</summary>A causal CTC model can still get the labels right by emitting
   them one tone later; the price shows up as delay. Force a deadline (e.g. score only spikes
   within N frames of the tone) to see the accuracy cost.</details>
5. ★★ Replace `nn.MultiheadAttention` with a relative-position attention (Transformer-XL or
   RoPE). Does the toy model care? Test generalization to utterances longer than in training by
   setting `ToneSpeech(max_len=12)` at evaluation time.
   <details><summary>Hint</summary>Absolute sinusoidal positions at unseen positions are a
   common cause of degradation on long inputs; relative schemes usually degrade more gracefully.
   Measure it rather than assume it.</details>
6. ★★ Write an 8x subsampling module (three stride-2 convs, or depthwise-separable convs as in
   FastConformer) with a correct `out_lengths`, and train the toy. Watch for $T' < U$ on short
   utterances.
7. ★★★ Implement chunk-by-chunk inference with a key/value cache and a conv-state cache for
   `ConformerCTC(chunk_size=4)` and show it reproduces the full masked forward to `1e-5`.
8. ★★★ Read the Zipformer paper's ablations: which component (multi-rate stacks, BiasNorm,
   Swoosh activations, ScaledAdam) contributes most?

## 10. Check your understanding

1. Why does 8x subsampling usually go together with a BPE vocabulary in CTC models?
2. In the Conformer block, which sub-module gives explicit local context, and how many weights does
   it need per channel?
3. Why are there two FFNs with factor ½ instead of one FFN?
4. A chunked model with `chunk_size=8` at 40 ms frames: what is the worst-case look-ahead a frame
   gets from attention?
5. Why is the causal mask alone not enough to make a Conformer streamable?
6. For a 10-second utterance and $d = 512$, does attention dominate the FLOPs of a block?

<details><summary>Answers</summary>

1. CTC needs at least as many frames as labels (plus repeats). At 12.5 frames/s, characters can
   outnumber frames; subword tokens are several characters long, so they fit.
2. The depthwise convolution in the conv module; `kernel` weights per channel (plus a bias).
3. Macaron-style: the paper found two half-step FFNs around attention and convolution work better
   than a single FFN; each residual is scaled by ½ so the total FFN contribution is comparable.
4. Up to 7 frames = 280 ms (the last frame of the chunk), for the first frame of the chunk; on
   average about half that. Plus the small look-ahead of the subsampling convs.
5. The depthwise convolution (and any other non-causal op) also mixes in future frames; it must be
   made causal with left-only padding.
6. No. 10 s ≈ 250 frames at 40 ms, far below $11.5 \times 512 \approx 5{,}900$; projections and
   FFNs dominate.

</details>

## 11. Further reading

- ⭐ Gulati, A., Qin, J., Chiu, C.-C., Parmar, N., Zhang, Y., Yu, J., Han, W., Wang, S., Zhang, Z.,
  Wu, Y., Pang, R. (2020). *Conformer: Convolution-augmented Transformer for Speech Recognition*.
  Interspeech 2020. [arXiv:2005.08100](https://arxiv.org/abs/2005.08100)
- ⭐ Yao, Z., Guo, L., Yang, X., Kang, W., Kuang, F., Yang, Y., Jin, Z., Lin, L., Povey, D. (2024).
  *Zipformer: A faster and better encoder for automatic speech recognition*. ICLR 2024.
  [arXiv:2310.11230](https://arxiv.org/abs/2310.11230)
- Rekesh, D., Koluguri, N. R., Kriman, S., Majumdar, S., Noroozi, V., Huang, H., Hrinchuk, O.,
  Puvvada, K., Kumar, A., Balam, J., Ginsburg, B. (2023). *Fast Conformer with Linearly Scalable
  Attention for Efficient Speech Recognition*. ASRU 2023.
  [arXiv:2305.05084](https://arxiv.org/abs/2305.05084)
- Vaswani, A. et al. (2017). *Attention Is All You Need*. NeurIPS 2017.
  [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
- Dai, Z. et al. (2019). *Transformer-XL: Attentive Language Models Beyond a Fixed-Length Context*.
  ACL 2019. [arXiv:1901.02860](https://arxiv.org/abs/1901.02860)
- Su, J. et al. (2021). *RoFormer: Enhanced Transformer with Rotary Position Embedding*.
  [arXiv:2104.09864](https://arxiv.org/abs/2104.09864)
- Kim, S. et al. (2022). *Squeezeformer: An Efficient Transformer for Automatic Speech
  Recognition*. NeurIPS 2022. [arXiv:2206.00888](https://arxiv.org/abs/2206.00888)
- Peng, Y., Dalmia, S., Lane, I., Watanabe, S. (2022). *Branchformer: Parallel MLP-Attention
  Architectures to Capture Local and Global Context for Speech Recognition and Understanding*.
  ICML 2022. [arXiv:2207.02971](https://arxiv.org/abs/2207.02971)
- Zhang, B. et al. (2020). *Unified Streaming and Non-streaming Two-pass End-to-end Model for
  Speech Recognition* (WeNet U2, dynamic chunk training). [arXiv:2012.05481](https://arxiv.org/abs/2012.05481)
- Noroozi, V. et al. (2023). *Stateful Conformer with Cache-based Inference for Streaming
  Automatic Speech Recognition*. [arXiv:2312.17279](https://arxiv.org/abs/2312.17279)
- Radford, A. et al. (2023). *Robust Speech Recognition via Large-Scale Weak Supervision*
  (Whisper). ICML 2023. [arXiv:2212.04356](https://arxiv.org/abs/2212.04356)

## Vietnamese corner

- **Tokens per second.** Vietnamese is written as space-separated syllables, and syllable-level
  or BPE vocabularies give short label sequences, so 8x subsampling is safe for CTC in a way that
  character-level targets would not be. Check $T' \ge U$ on your fastest speakers anyway
  (`out_lengths` vs token counts over the training set).
- **Tones need context.** A tone is a pitch contour (and voice quality) spread over a whole
  syllable, typically longer than one 40-80 ms encoder frame. Local conv context plus a few frames
  of attention look-ahead are what let a streaming model separate, for example, *ma / má / mà /
  mả / mã / mạ*. Very small chunks or strictly causal models may hurt tone accuracy more than they
  hurt English; measure CER on tone-marked characters separately (Lecture 11) when you tune
  `chunk_size`.
- **Pitch in the features.** 80-bin log-mels resolve low harmonics only coarsely. Many systems
  rely on the encoder to infer pitch from harmonic patterns; adding explicit pitch features is an
  old trick from hybrid systems that you can try as an experiment.

← [Lecture 02](../02_ctc/README.md) · [Course index](../README.md) · [Lecture 04](../04_aed_whisper/README.md) →
