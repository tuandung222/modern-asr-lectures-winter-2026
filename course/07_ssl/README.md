# Lecture 07 · Self-supervised speech representations

> **Level** intermediate · **Time** ~3 h (reading + lab) ·
> **Prerequisites** Lecture 02 (CTC), Lecture 03 (Transformer/Conformer encoders) ·
> **Runtime** GPU (T4 is enough; CPU runs a reduced smoke version) · _Last updated: 2026-12-18 23:25 (GMT+7)_

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/07_ssl.ipynb)

**Code:** [`text/normalize.py`](../../src/modern_asr/text/normalize.py) (labels),
[`backends/engines.py`](../../src/modern_asr/backends/engines.py) (`hf` backend) ·
**Lab:** [`notebooks/py/07_ssl.py`](../../notebooks/py/07_ssl.py)

## Learning objectives
- **Explain** the pre-train / fine-tune recipe and why it lets a few hours of transcribed speech
  produce a usable recognizer.
- **Compare** the training targets of wav2vec 2.0 (contrastive, learned quantizer), HuBERT (offline
  clusters), WavLM (denoising), BEST-RQ (random-projection quantizer) and w2v-BERT.
- **Measure** what the layers of a pre-trained encoder contain (layer similarity with CKA, noise
  robustness, what CTC fine-tuning changes) with Hugging Face `transformers`.
- **Build** a Vietnamese character vocabulary that keeps every diacritic, and **fine-tune** a
  multilingual SSL encoder with a CTC head on streamed FLEURS-vi data.
- **Choose** between XLS-R, MMS, w2v-BERT 2.0 and Omnilingual-style encoders for a low-resource
  language, and know where SSL encoders sit in 2026 systems.

## 1. Motivation
Lectures 02-05 trained acoustic models from transcribed audio only. That works when you have
thousands of hours of transcripts. For most of the world's languages, domains and accents you have
a few hours, and transcribing more is slow and expensive. Unlabeled audio, on the other hand, is
plentiful: broadcasts, podcasts, call recordings, videos.

Self-supervised learning (SSL) uses that unlabeled audio. A large encoder is **pre-trained** to
solve a pretext task that needs no transcripts, typically "predict what is hidden behind a mask".
To solve it, the encoder has to learn phonetic structure, speaker and channel invariance, and some
lexical context. Then a small output layer is added and the whole thing is **fine-tuned** with CTC
on the little labeled data you have. The wav2vec 2.0 paper reports, in its abstract, 4.8 / 8.2 WER
on LibriSpeech test-clean / test-other after fine-tuning on **ten minutes** of labeled data (with
53k hours of unlabeled pre-training audio and a language model). That result is why SSL changed
low-resource ASR.

```mermaid
flowchart LR
    U[(unlabeled audio<br/>10k-4.5M hours)] --> P[pre-train encoder<br/>masked prediction]
    P --> E[SSL encoder]
    L[(labeled audio<br/>minutes-hours)] --> F[fine-tune encoder + CTC head]
    E --> F
    F --> M[ASR model]
```

## 2. wav2vec 2.0

### 2.1 Architecture
wav2vec 2.0 (Baevski et al., 2020) works directly on the 16 kHz waveform:

1. **Feature encoder**: 7 temporal convolutions with strides (5, 2, 2, 2, 2, 2, 2), total stride 320
   samples, so one latent vector $z_t$ every **20 ms** (~50 per second), each seeing ~25 ms of audio.
2. **Context network**: a Transformer (BASE: 12 layers, width 768, 95M parameters; LARGE: 24 layers,
   width 1024, ~317M) over the latents, with a convolutional relative positional embedding. Its
   outputs $c_t$ are the contextual representations.
3. **Quantization module** (pre-training only): maps each $z_t$ to a discrete code $q_t$ using
   product quantization (G = 2 codebooks of V = 320 entries) and Gumbel-softmax, so the codebook is
   learned jointly.

The lab prints the stride (320) and measures ~50 frames per second directly from the hidden states.

### 2.2 The pretext task
Before the Transformer, a fraction of time steps is **masked**: start indices are sampled with
probability $p = 0.065$ and the following $M = 10$ steps are replaced by a learned mask vector,
which covers roughly half of all frames. For each masked step $t$, the model must identify the true
quantized latent $q_t$ among $K$ distractors $\tilde q$ sampled from other masked steps of the same
utterance:

$$\mathcal L_m = -\log \frac{\exp(\mathrm{sim}(c_t, q_t)/\kappa)}{\sum_{\tilde q \in Q_t} \exp(\mathrm{sim}(c_t, \tilde q)/\kappa)}$$

with cosine similarity and temperature $\kappa$. A **diversity loss** encourages using all codebook
entries (otherwise the quantizer collapses to a few codes and the task becomes trivial). Two
design points matter: the targets are *discrete* (the model cannot win by copying fine acoustic
detail) and *contextual prediction* is required (the masked span is too long to interpolate).

### 2.3 Fine-tuning with CTC
For ASR, the quantizer is dropped and a randomly initialized linear layer maps $c_t$ to the output
vocabulary (characters for the original models), trained with CTC (Lecture 02). The paper's recipe:
the CNN feature encoder stays frozen; for the first updates only the new output layer is trained,
then the Transformer is unfrozen; time and channel masking (SpecAugment-style) continue during
fine-tuning as regularization.

## 3. Predictive SSL: HuBERT, WavLM, BEST-RQ, w2v-BERT

The contrastive task needs negatives and a learned quantizer that can be unstable. The other big
family turns the task into **classification of masked frames into discrete targets**, like BERT's
masked language modeling. The families differ in *where the targets come from*.

| method | targets for masked frames | notes |
|---|---|---|
| wav2vec 2.0 (2020) | learned quantizer, contrastive with distractors | joint quantizer training |
| HuBERT (2021) | k-means cluster ids, computed **offline** | iterate: MFCC clusters → clusters of the model's own features |
| WavLM (2022) | HuBERT-style clusters | input is mixed with noise / another speaker (denoising); gated relative position bias |
| w2v-BERT (2021) | contrastive (lower layers) **and** masked prediction of quantized ids (upper layers) | combines both |
| BEST-RQ (2022) | ids from a **frozen random** projection + **frozen random** codebook | no learned tokenizer at all |

### 3.1 HuBERT
HuBERT (Hsu et al., 2021) predicts, for masked frames, a cluster id produced by an *offline*
clustering step. The loss is cross-entropy on masked positions:

$$\mathcal L = -\sum_{t \in \mathcal M} \log p\big(z_t \mid \tilde X, t\big).$$

The first iteration clusters MFCC features (k-means, 100 clusters for BASE); the second iteration
clusters hidden features of the first-iteration model (500 clusters), which are much more phonetic.
The insight: the targets do not need to be good, only *consistent*; masked prediction forces the
model to combine acoustic and contextual evidence, and better targets come for free on the next
iteration.

### 3.2 WavLM
WavLM (Chen et al., 2022) keeps HuBERT's masked prediction but corrupts the input with noise or an
overlapping utterance from another speaker, while the targets stay those of the clean main speaker:
the model learns to *denoise* and to separate speakers. With gated relative position bias and more
diverse pre-training data (94k hours for the Large model), it was strong across the SUPERB benchmark,
especially on speaker verification, diarization and overlapping speech.

### 3.3 BEST-RQ
BEST-RQ (Chiu et al., 2022) removes the learned tokenizer completely. Speech features $x_t$ (log-mels)
are projected by a **random, frozen** matrix $A$ and assigned to the nearest entry of a **random,
frozen** codebook $\{c_i\}$ (both vectors normalized):

$$y_t = \arg\min_i \big\lVert \mathrm{norm}(c_i) - \mathrm{norm}(A x_t) \big\rVert_2 .$$

The encoder (a Conformer in the paper) is trained to predict $y_t$ for masked frames. Because the
quantizer has no parameters to learn, it cannot collapse and it decouples target quality from
encoder training, which makes it simple to scale; Google's USM (Zhang et al., 2023) used BEST-RQ
pre-training at the scale of millions of hours. SeamlessM4T v1's w2v-BERT 2.0 encoder also added a
random-projection quantizer loss; per its model card, the 4.5M-hour v2 release removed it.

### 3.4 What changed in practice
For a practitioner the choice is rarely "which objective"; it is "which **released checkpoint**".
The objectives explain the checkpoints' personalities: wav2vec 2.0 / XLS-R / MMS are strong CTC
starting points; WavLM is the go-to for speaker and overlap tasks; Conformer-based encoders trained
with BEST-RQ-style or w2v-BERT-style objectives work well with log-mel input and as encoders inside
larger systems.

## 4. Multilingual pre-training

Phones are shared across languages, so pre-training on many languages helps each of them, most of
all the low-resource ones. The main open checkpoint families:

| model | year | pre-training data (as reported) | sizes | notes |
|---|---|---|---|---|
| XLSR-53 (Conneau et al.) | 2020 | 56k h, 53 languages | 300M | first large multilingual wav2vec 2.0 |
| XLS-R (Babu et al.) | 2021 | ~436k h, 128 languages | 300M, 1B, 2B | `facebook/wav2vec2-xls-r-300m` is the lab's model |
| MMS (Pratap et al.) | 2023 | ~1,400 languages | 300M, 1B | ASR for 1,100+ languages; CTC with per-language adapters |
| w2v-BERT 2.0 (Seamless) | 2023 | 4.5M h, 143+ languages (model card) | ~600M, 24 Conformer layers | encoder of SeamlessM4T v2; MIT license |
| Omnilingual ASR (Meta) | 2025 | 1,600+ languages | 300M to 7B | scales SSL pre-training to 7B; encoder-decoder with an LLM-inspired decoder (paper abstract) |

For Vietnamese all of these include Vietnamese audio in pre-training, and community fine-tunes of
XLS-R / w2v-BERT 2.0 on Vietnamese are common. A language-specific example: **VietASR** (Zhuo et
al., 2025) pre-trains a 68M-parameter Zipformer on about 70,000 hours of unlabeled Vietnamese audio
with an iterative, ASR-biased SSL scheme and fine-tunes on 50 hours of labeled data; the authors
report better results than Whisper large-v3 on their real-world test sets (self-reported; see
[docs/vietnamese.md](../../docs/vietnamese.md)).

## 5. What is inside a pre-trained encoder?

### 5.1 Layers are not equal
Probing studies ask which layer encodes which property. For pre-trained wav2vec 2.0, Pasad et al.
(2021) found an "autoencoder-style" pattern: going deeper, representations move away from the
input features (the shallowest layers encode acoustic features, then phonetic, then word-level
information), and then the **last layers of the pre-trained model move back** toward the input.
ASR fine-tuning changes the top layers most and breaks that reverse trend. Two practical
consequences:
- **Feature extraction** for a downstream task should not blindly take the last layer. The SUPERB
  benchmark (Yang et al., 2021) learns a weighted sum over all layers for exactly this reason.
- **Fine-tuning** has the most to rewrite at the top. Pasad et al. re-initialized the final 1-3
  layers of `wav2vec2-base` before fine-tuning and got lower WER than the standard recipe, with the
  largest gains in their 10-minute labeled setting.

### 5.2 Measuring similarity: linear CKA
To compare two layers on the same $n$ frames, stack their outputs as matrices $X \in \mathbb R^{n
\times d_1}$, $Y \in \mathbb R^{n \times d_2}$, center the columns, and compute linear Centered
Kernel Alignment (Kornblith et al., 2019):

$$\mathrm{CKA}(X, Y) = \frac{\lVert Y^\top X \rVert_F^2}{\lVert X^\top X \rVert_F\,\lVert Y^\top Y \rVert_F}.$$

It is 1 when the two representations are equal up to rotation and scale, and near 0 when they are
unrelated. The lab computes a layer × layer CKA matrix for `wav2vec2-base`, a noise-robustness curve
(cosine similarity of each layer's frames for clean vs 10 dB-noisy input), and CKA between each
layer of `wav2vec2-base` and the same layer of `wav2vec2-base-960h` (the same checkpoint after CTC
fine-tuning on 960 h). The function, from the notebook:

```python
# notebooks/py/07_ssl.py
def linear_cka(x: torch.Tensor, y: torch.Tensor) -> float:
    x = (x - x.mean(0)).double()
    y = (y - y.mean(0)).double()
    num = (y.T @ x).norm() ** 2
    return float(num / ((x.T @ x).norm() * (y.T @ y).norm()))
```

## 6. Fine-tuning an SSL encoder with CTC for Vietnamese

### 6.1 The output vocabulary
For a character CTC model, Vietnamese diacritics are not decoration: `a à á ả ã ạ ă ằ ắ ẳ ẵ ặ â ầ
…` are different symbols, and dropping one is a real error. Two choices make the vocabulary
robust:

1. **Generate it, don't collect it.** Collecting characters from a small training set misses rare
   letters (a test sentence with `ỹ` then maps to `<unk>`). The lab generates the complete set: 12
   vowel letters (`a ă â e ê i o ô ơ u ư y`) × 6 tones = 72 precomposed vowels, the consonants
   including `đ`, the foreign letters `f j w z`, digits and the apostrophe, plus `<pad>` (used as the
   CTC blank), `<unk>` and the word delimiter `|`: **107 symbols**.
2. **Normalize labels exactly like the references you will score against**: NFC (one code point per
   letter, so `ệ` is one symbol, not three), lowercase, no punctuation, one tone-placement style.

#### Code walkthrough: `normalize_vi`
The labels go through the same function that `masr bench` uses for scoring:

```python
# src/modern_asr/text/normalize.py
def _basic(text: str, form: Literal["NFC", "NFKC"]) -> str:
    text = unicodedata.normalize(form, text).lower()
    text = text.replace("’", "'").replace("‘", "'").replace("`", "'")
    text = _NON_WORD.sub(" ", text)
    text = re.sub(r"(?<!\w)'|'(?!\w)", " ", text)  # quotes, not in-word apostrophes (don't, it's)
    return _WS.sub(" ", text).strip()


def normalize_vi(text: str, tone_style: Literal["old", "new"] = "old") -> str:
    # NFC (not NFKC) keeps Vietnamese letters intact; then unify tone placement.
    return normalize_vi_tone_placement(_basic(text, "NFC"), tone_style)
```

`_NON_WORD` keeps letters (`\w` includes all Vietnamese letters), digits, spaces and apostrophes,
so the normalized text only contains symbols of the generated vocabulary (the lab counts the
out-of-vocabulary characters in the training labels; it should be 0). The tone-placement step maps
"hoà/thuỷ/khoẻ" to "hòa/thủy/khỏe", so the model is not asked to learn two spellings of one syllable.

A **syllable vocabulary** (each space-separated Vietnamese syllable is one token) is the
alternative: much larger, closed in practice, and the CTC output rate drops to the syllable rate.
It removes spelling errors inside syllables but cannot produce unseen syllables or foreign words
(exercise 4).

### 6.2 The model and the training loop
```python
# notebooks/py/07_ssl.py
model = Wav2Vec2ForCTC.from_pretrained(
    FT_MODEL,  # "facebook/wav2vec2-xls-r-300m" on GPU
    vocab_size=len(tokenizer),
    pad_token_id=tokenizer.pad_token_id,  # <pad> is the CTC blank
    ctc_loss_reduction="mean",
    ctc_zero_infinity=True,
    layerdrop=0.0,
    mask_time_prob=0.05,
).to(device)
model.freeze_feature_encoder()
```

- The checkpoint has no CTC head; `from_pretrained` reports `lm_head` as newly initialized. That is
  expected.
- `freeze_feature_encoder()` keeps the CNN fixed: it saves memory and is standard practice.
- `ctc_zero_infinity=True` zeroes the loss of an utterance whose label is longer than its frames
  allow, instead of producing `inf` and NaN gradients.
- The head gets a larger learning rate (1e-3) than the pre-trained body (1e-4), with a short linear
  warm-up: a cheap substitute for the "train the head first" phase of the original recipe.
- Labels: the tokenizer maps spaces to `|`; padded label positions are set to `-100` so that the
  loss ignores them.
- Mixed precision on GPU (bf16 where supported, fp16 + `GradScaler` on a T4). `Wav2Vec2ForCTC`
  computes the CTC loss on float32 log-probs internally.

For **w2v-BERT 2.0** the same recipe applies with `Wav2Vec2BertForCTC` and its own feature
extractor: per the checkpoint's `preprocessor_config.json`, `facebook/w2v-bert-2.0` takes 80-bin
log-mel features (stacked in pairs, "stride 2"), not raw waveforms, via `SeamlessM4TFeatureExtractor`.

### 6.3 What to expect from a short run
CTC fine-tuning has a characteristic loss curve. First the loss drops fast while the new head learns
to predict blank almost everywhere (the cheapest way to reduce CTC loss); greedy decoding then
outputs nothing. Later, often after a plateau of hundreds to thousands of updates, the model starts
placing characters and the loss drops again. The lab runs 300 steps on ~160 utterances (a few tens
of minutes of audio) on GPU: the loss goes down, and the transcripts are still poor or empty.
**That is not a usable model and is not meant to be.** Realistic VI fine-tuning uses tens of hours,
thousands of steps, a tuned schedule, a held-out dev set, and usually an n-gram LM (Lecture 06);
Lecture 12 covers the full recipe and its traps.

## 7. SSL in 2026
- **Inside bigger systems.** Most large 2026 recognizers still start from a pre-trained audio
  encoder, but the decoder on top is often a transducer or an LLM (Lecture 08) rather than a single
  CTC layer.
- **Still the cheapest strong baseline for a new language or domain.** A fine-tuned XLS-R / MMS /
  w2v-BERT 2.0 CTC model is small, fast, has no hallucination mode of the autoregressive kind, and
  can be fused with an n-gram LM and hotwords (Lecture 06).
- **In-domain pre-training pays off.** VietASR's result, if it holds up on your data, says that
  pre-training on large amounts of *in-language, in-domain* unlabeled audio can beat a much larger
  general model with very little labeled data.

## 8. Lab
Notebook: [`notebooks/07_ssl.ipynb`](../../notebooks/07_ssl.ipynb). GPU (Colab T4 is enough), about
10 minutes; downloads `wav2vec2-base` (~0.4 GB), `wav2vec2-base-960h` (~0.4 GB) and
`wav2vec2-xls-r-300m` (~1.3 GB), plus a few hundred FLEURS-vi utterances streamed from the Hub. On
CPU the notebook still runs end to end with `wav2vec2-base` and 12 training steps.

**Part A: inside a pre-trained encoder.**
1. Load `facebook/wav2vec2-base` with `Wav2Vec2Model`; print the CNN strides (320 samples = 20 ms)
   and measure frames per second on 6 LibriSpeech utterances.
2. Layer × layer linear CKA heatmap.
3. Noise robustness per layer at 10 dB SNR.
4. CKA between pre-trained and CTC-fine-tuned (`wav2vec2-base-960h`) layers, and greedy WER of the
   fine-tuned model on the same utterances.

**Part B: CTC fine-tuning on Vietnamese.**
1. Generate the 107-symbol vocabulary and a `Wav2Vec2CTCTokenizer` (no BOS/EOS).
2. Stream FLEURS-vi train (a `DatasetSpec` copied from `fleurs-vi` with `split="train"`), keep
   utterances ≤ 12 s, normalize labels with `normalize_vi`.
3. `Wav2Vec2ForCTC` on `facebook/wav2vec2-xls-r-300m`, frozen CNN, 300 steps, batch 4.
4. Plot the loss; greedy-decode a few train and test utterances, CER/WER.
5. Save model + processor and reload them through `load_backend("hf:<dir>")`.

Equivalent CLI once you have a fine-tuned directory:
```bash
masr bench -m hf:/content/w2v-vi-ctc -d fleurs-vi --limit 200
masr bench -m phowhisper-large -d fleurs-vi --limit 200     # a strong VI baseline to compare with
```
Expected outputs: frames per second ≈ 50; part A curves are qualitative and vary with the utterances;
part B loss decreases, and CER/WER after a few hundred steps is high (results vary; often empty
outputs).

## 9. Common pitfalls
- **Collected instead of generated vocabulary.** Rare diacritic letters missing from a small training
  set become `<unk>` at test time. Generate the full Vietnamese character set.
- **NFD text.** If labels are NFD, `ệ` becomes three symbols that are not in the vocabulary. Normalize
  to NFC (`normalize_vi` does) and count OOV characters before training.
- **Tokenizer adds BOS/EOS.** `Wav2Vec2CTCTokenizer` defaults to `<s>`/`</s>`; if they are not in your
  vocabulary they are appended as extra ids and `len(tokenizer)` no longer matches the head. Pass
  `bos_token=None, eos_token=None` and set `vocab_size=len(tokenizer)`.
- **Attention mask and padding.** Checkpoints with group-norm feature encoders (`wav2vec2-base`) were
  trained without attention masks: their feature extractor has `return_attention_mask=False`, and
  padded batches rely on zero padding. Layer-norm checkpoints (XLS-R, `wav2vec2-large-*-lv60`) take
  the mask. Use the feature extractor that ships with the checkpoint.
- **Wrong sample rate.** wav2vec 2.0 models expect 16 kHz. `iter_dataset` / `load_audio` already
  resample; your own loader must too.
- **Judging a run by the first plateau.** Empty outputs after a few hundred steps do not mean the
  setup is broken; NaN or a loss that never decreases does. Check `ctc_zero_infinity`, the learning
  rate, and that labels are not all `-100`.
- **Evaluating on training speakers.** FLEURS splits by sentence; with your own data, split by
  speaker, or the WER will be optimistic.
- **Layerdrop and hidden states.** In `train()` mode with `layerdrop > 0`, dropped layers are skipped
  and `output_hidden_states` returns fewer tensors. Extract representations in `eval()` mode.

## 10. Exercises
1. ★ Change the noise in Part A to 0 dB and to babble (sum of other utterances). Which layers are
   most robust in each case?
2. ★★ Train longer: 2,000 steps on 500+ FLEURS-vi utterances. Plot the
   loss and the greedy CER every 200 steps. At which step does the model "take off"?
   <details><summary>Hint</summary>Log the fraction of non-blank argmax frames together with the
   loss; the take-off is when it jumps from ~0 to the character rate.</details>
3. ★★ Replace `facebook/wav2vec2-xls-r-300m` with `facebook/wav2vec2-base` (English-only
   pre-training) at the same budget. How much does multilingual pre-training help on Vietnamese?
4. ★★ Syllable vocabulary: build the token set from the space-separated syllables of the FLEURS-vi
   train transcripts plus `<unk>`. Compare vocabulary size, OOV rate on the test set, and CER/WER
   after the same number of steps as the character model.
5. ★★ Re-initialize the top 2 Transformer layers of the encoder before fine-tuning (Pasad et al.,
   2021) and compare the loss curve and CER with the standard recipe at equal steps.
6. ★★★ Fine-tune `facebook/w2v-bert-2.0` with `Wav2Vec2BertForCTC` (log-mel input via its feature
   extractor). Compare with XLS-R at equal steps and equal GPU time.
7. ★★★ Add the n-gram LM of Lecture 06 to your best checkpoint (pyctcdecode + KenLM trained on
   Vietnamese text that excludes FLEURS test sentences) and measure the WER gain.

## 11. Check your understanding
1. What does wav2vec 2.0 predict for a masked frame, and why are the targets discrete?
2. How does HuBERT obtain its targets, and why does it iterate?
3. What is random in BEST-RQ, and why is that not a problem?
4. Why is the last layer of a pre-trained (not fine-tuned) wav2vec 2.0 often a poor feature for
   downstream tasks?
5. Name three settings that make CTC fine-tuning of an SSL encoder stable on little data.
6. Why generate the Vietnamese character vocabulary rather than collect it from the training set?

<details><summary>Answers</summary>

1. The quantized latent of that frame, chosen among distractors (contrastive loss). Discrete
   targets prevent solving the task by copying low-level acoustic detail and push the model toward
   categorical, phone-like units.
2. From offline k-means clustering: first on MFCCs, then on the hidden features of the previous
   iteration's model. The first targets are crude; masked prediction still learns useful features,
   whose clusters are better targets for the next round.
3. The projection matrix and the codebook are random and frozen. The targets only need to be a
   consistent discretization of the input; the encoder does the learning, and a frozen quantizer
   cannot collapse.
4. The top layers specialize in the pre-training objective; Pasad et al. (2021) found they move
   back toward the input features and hold less phonetic/word information than the middle layers.
5. Freeze the CNN feature encoder; warm up (or train the head first) with a higher LR for the new
   head; `ctc_zero_infinity=True`; masking/layerdrop tuned for the data size; mixed precision with
   proper loss scaling.
6. A small training set misses rare letters (e.g. `ỹ`, `ẵ`), which then become `<unk>` at test time
   and can never be predicted; the full set is small (72 vowels + consonants + digits).

</details>

## 12. Further reading
- ⭐ Baevski, A., Zhou, H., Mohamed, A., Auli, M. (2020). *wav2vec 2.0: A Framework for
  Self-Supervised Learning of Speech Representations*. NeurIPS 2020.
  [arXiv:2006.11477](https://arxiv.org/abs/2006.11477).
- ⭐ Hsu, W.-N., Bolte, B., Tsai, Y.-H. H., Lakhotia, K., Salakhutdinov, R., Mohamed, A. (2021).
  *HuBERT: Self-Supervised Speech Representation Learning by Masked Prediction of Hidden Units*.
  IEEE/ACM TASLP. [arXiv:2106.07447](https://arxiv.org/abs/2106.07447).
- Chen, S., et al. (2022). *WavLM: Large-Scale Self-Supervised Pre-Training for Full Stack Speech
  Processing*. IEEE JSTSP. [arXiv:2110.13900](https://arxiv.org/abs/2110.13900).
- Chiu, C.-C., Qin, J., Zhang, Y., Yu, J., Wu, Y. (2022). *Self-supervised Learning with
  Random-projection Quantizer for Speech Recognition*. ICML 2022.
  [arXiv:2202.01855](https://arxiv.org/abs/2202.01855). BEST-RQ.
- Chung, Y.-A., et al. (2021). *w2v-BERT: Combining Contrastive Learning and Masked Language Modeling
  for Self-Supervised Speech Pre-Training*. ASRU 2021. [arXiv:2108.06209](https://arxiv.org/abs/2108.06209).
- Conneau, A., Baevski, A., Collobert, R., Mohamed, A., Auli, M. (2020). *Unsupervised Cross-lingual
  Representation Learning for Speech Recognition*. [arXiv:2006.13979](https://arxiv.org/abs/2006.13979). XLSR-53.
- Babu, A., et al. (2021). *XLS-R: Self-supervised Cross-lingual Speech Representation Learning at
  Scale*. [arXiv:2111.09296](https://arxiv.org/abs/2111.09296).
- Pratap, V., et al. (2023). *Scaling Speech Technology to 1,000+ Languages*.
  [arXiv:2305.13516](https://arxiv.org/abs/2305.13516). MMS.
- Seamless Communication, et al. (2023). *Seamless: Multilingual Expressive and Streaming Speech
  Translation*. [arXiv:2312.05187](https://arxiv.org/abs/2312.05187). w2v-BERT 2.0 (§3.2.1);
  checkpoint: [facebook/w2v-bert-2.0](https://huggingface.co/facebook/w2v-bert-2.0).
- Zhang, Y., et al. (2023). *Google USM: Scaling Automatic Speech Recognition Beyond 100 Languages*.
  [arXiv:2303.01037](https://arxiv.org/abs/2303.01037).
- Omnilingual ASR team, Meta (2025). *Omnilingual ASR: Open-Source Multilingual Speech Recognition for
  1600+ Languages*. [arXiv:2511.09690](https://arxiv.org/abs/2511.09690) ·
  [code](https://github.com/facebookresearch/omnilingual-asr).
- Zhuo, J., et al. (2025). *VietASR: Achieving Industry-level Vietnamese ASR with 50-hour Labeled Data
  and Large-Scale Speech Pretraining*. Interspeech 2025. [arXiv:2505.21527](https://arxiv.org/abs/2505.21527).
- Pasad, A., Chou, J.-C., Livescu, K. (2021). *Layer-wise Analysis of a Self-supervised Speech
  Representation Model*. ASRU 2021. [arXiv:2107.04734](https://arxiv.org/abs/2107.04734).
- Kornblith, S., Norouzi, M., Lee, H., Hinton, G. (2019). *Similarity of Neural Network
  Representations Revisited*. ICML 2019. [arXiv:1905.00414](https://arxiv.org/abs/1905.00414).
- Yang, S.-w., et al. (2021). *SUPERB: Speech processing Universal PERformance Benchmark*.
  Interspeech 2021. [arXiv:2105.01051](https://arxiv.org/abs/2105.01051).

## Vietnamese corner
- **Keep the diacritics in the output units.** A character model must predict tone and vowel marks;
  precomposed NFC letters make each toned vowel one CTC symbol (72 vowel symbols). The alternative,
  NFD (base letter + combining marks as separate tokens), shortens the vocabulary but lengthens the
  label sequence and lets the model emit marks in impossible places.
- **Tone is acoustic, but not only local.** Tones are carried by pitch contour and voice quality
  across the syllable; SSL encoders pre-trained on multilingual audio including tonal languages
  (XLS-R, MMS, w2v-BERT 2.0) are a better start than English-only checkpoints (exercise 3 measures
  it).
- **Data.** FLEURS vi_vn is read Wikipedia sentences (fine for a lab, not your domain); Common Voice
  vi, VIVOS and VLSP sets are the usual next steps, and large unlabeled in-domain audio is where SSL
  shines (VietASR). Check licenses ([docs/vietnamese.md](../../docs/vietnamese.md)).
- **Dialects.** Pre-training audio should cover Northern, Central and Southern speech; report CER/WER
  per region when you can.
- **Score with the same normalizer** (`normalize_vi`: NFC + one tone-placement style), and report CER
  next to WER: a single wrong tone mark is a full word (syllable) error but a single character error.

← [Lecture 06](../06_decoding_lm/README.md) · [Course index](../README.md) · [Lecture 08](../08_speech_llm/README.md) →
