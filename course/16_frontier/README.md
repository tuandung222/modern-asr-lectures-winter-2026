# Lecture 16 · Frontier: where ASR is going (as of December 2026)

> **Level** advanced · **Time** ~3 h (reading + lab) ·
> **Prerequisites** Lecture 02, 04, 05, 08, 09, 11 · **Runtime** CPU (GPU optional) · _Last updated: 2026-12-18 23:00 (GMT+7)_

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/16_frontier.ipynb)

**Code:** [`decoding/ctc.py`](../../src/modern_asr/decoding/ctc.py) (`greedy_decode`) ·
[`models/conformer.py`](../../src/modern_asr/models/conformer.py) (`chunk_attention_mask`) ·
[`metrics/wer.py`](../../src/modern_asr/metrics/wer.py) ·
**Notebook source:** [`notebooks/py/16_frontier.py`](../../notebooks/py/16_frontier.py) ·
**Model landscape:** [`docs/landscape-2026.md`](../../docs/landscape-2026.md)

This lecture has a date on it. Everything below was checked against the cited abstract, model card or
repository on 2026-12-18; claims marked *(landscape)* come from the course's
[landscape snapshot](../../docs/landscape-2026.md), which is compiled from secondary coverage and not
re-measured. Re-check before relying on any of it.

## Learning objectives
- **Measure** where an autoregressive recognizer spends its time (encoder vs per-token decoder steps) and how the KV cache changes the cost.
- **Explain** the three families of non-autoregressive decoders (CTC, iterative mask-predict / masked diffusion, single-pass transcript editing) and what each gives up.
- **Describe** how one model can serve both streaming and offline use (dynamic chunk / attention-window training) and connect it to `chunk_attention_mask`.
- **Summarize** the 2026 directions in speaker-attributed long-form ASR, full-duplex voice agents and massively multilingual ASR, with their primary sources.
- **Read** a leaderboard critically: normalization, RTFx conditions, data contamination and unverifiable entries.

## 1. Motivation

By Lecture 08 we had two kinds of strong recognizers. **CTC and transducer** models (Parakeet,
Zipformer) are fast and monotonic but have only a weak implicit language model. **Attention
encoder-decoders and speech-LLMs** (Whisper, Canary, Qwen3-ASR, Granite Speech) are the most accurate,
punctuate and follow prompts, but they decode **one token at a time**. The Open ASR Leaderboard paper
(Srivastav et al., 2025) states the trade-off plainly: Conformer encoders with transformer-based decoders
achieve the best average WER, while CTC and TDT decoders offer superior RTFx.

The frontier question of 2026 is whether we can have both: speech-LLM accuracy at CTC-like speed,
in one model that streams when needed, knows who is speaking, holds a conversation and covers
thousands of languages. This lecture surveys the answers so far, and the lab measures the cost that
motivates most of them.

## 2. Why autoregressive decoding is the bottleneck

For one utterance at batch size 1, with encoder time $t_\text{enc}$, $N$ output tokens and per-step
decoder time $t_\text{step}$:

$$
\text{latency}_\text{AR} \approx t_\text{enc} + N \cdot t_\text{step}, \qquad
\text{latency}_\text{CTC} \approx t_\text{enc}', \qquad
\text{latency}_\text{iter} \approx t_\text{enc} + K \cdot t_\text{pass},
$$

where $K$ is a small, fixed number of refinement passes over the whole sequence. Three consequences:

1. **$N$ grows with what is said**, not with the audio length: fast speakers, numbers spelled out,
   punctuation tokens and hallucinated repetitions all add steps.
2. **$t_\text{step}$ is latency-bound, not FLOP-bound, on GPUs.** Each step reads all decoder weights
   from memory to produce one token. Batching many utterances amortizes the reads (that is how
   servers reach high RTFx, Lecture 14), but it does not reduce the $N$ *sequential* steps a single
   user waits for. In a speech-LLM the "decoder" is a language model with roughly 0.6-7B parameters, so each step
   is expensive.
3. **Without a KV cache**, step $i$ re-processes all $i$ previous tokens and the total cost becomes
   $\sum_{i=1}^{N} O(i) = O(N^2)$; every production runtime caches keys and values.

A CTC model avoids the loop entirely: it emits a distribution for every frame in one forward pass, and
decoding is argmax-collapse-drop-blanks. The price is the **conditional independence** assumption:
each frame's label is predicted without seeing the others, so CTC has no internal language model and
struggles with spelling, rare words and formatting (Lecture 02, Lecture 06).

### Code walkthrough: CTC greedy decoding is not a loop over the network
```python
# src/modern_asr/decoding/ctc.py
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

The Python loop here runs over **already computed** frame posteriors, costs microseconds, and never
calls the network again. Compare with the notebook's `whisper_greedy`, where every iteration of the
loop is a full decoder forward pass. The notebook uses this exact function to decode
`facebook/wav2vec2-base-960h` (its blank is the tokenizer's `<pad>` id).

## 3. Non-autoregressive decoders: from CTC to editing and diffusion

```mermaid
flowchart TB
  subgraph AR["Autoregressive (Whisper, speech-LLMs)"]
    A1[encoder] --> A2[decoder step 1] --> A3[step 2] --> A4[...] --> A5[step N]
  end
  subgraph CTC["CTC (wav2vec2, Parakeet-CTC)"]
    C1[encoder] --> C2[frame posteriors] --> C3[argmax + collapse]
  end
  subgraph ITER["Iterative: mask-predict / masked diffusion"]
    I1[encoder] --> I2[all positions masked] --> I3[predict all, re-mask low confidence] --> I4[repeat K times]
  end
  subgraph EDIT["Single-pass editing (NLE, Granite Speech 4.1 NAR)"]
    E1[CTC encoder] --> E2[draft hypothesis + insertion slots] --> E3[bidirectional LLM edits all positions] --> E4[CTC collapse]
  end
```

### 3.1 Iterative refinement: mask-predict and Mask-CTC
**Mask-Predict** (Ghazvininejad et al., 2019) introduced parallel decoding of a conditional masked
language model for translation: predict every target token at once, re-mask the least confident ones,
predict again, for a fixed number of iterations. **Mask CTC** (Higuchi et al., Interspeech 2020)
brought this to ASR: start from the CTC greedy output, mask its low-confidence tokens, and fill them
with a conditional masked LM decoder conditioned on the encoder. The CTC draft fixes the output length;
the masked decoder supplies the missing language-model context.

### 3.2 Masked diffusion decoders: MDM-ASR
**MDM-ASR** (Yen, Ku, Jukić, Siniscalchi; arXiv 2602.18952, Feb 2026, submitted to Interspeech 2026)
frames NAR ASR as a **masked diffusion model**. Per its abstract: a pre-trained speech encoder is
paired with a Transformer diffusion decoder that is conditioned on acoustic features and a partially
masked transcript and predicts tokens in parallel. Two additions target the classic NAR weaknesses:
*Iterative Self-Correction Training*, which exposes the model to its own intermediate predictions to
reduce the train/inference mismatch, and a *Position-Biased Entropy-Bounded Confidence-based sampler*
that decides which positions to unmask at each step. The abstract reports consistent gains over prior
NAR models and accuracy competitive with strong AR baselines while keeping parallel decoding (it does
not give numbers; read the paper's tables).

Masked diffusion is mask-predict with a principled noise schedule: at step $k$ a fraction of positions
is masked, the model predicts all of them, and the sampler commits the confident ones. $K$ (the number
of steps) becomes a knob that trades accuracy for latency, independently of the transcript length.

### 3.3 Single-pass transcript editing: NLE and Granite Speech 4.1 NAR
**NLE** (Dekel, Thomas, Fukada, Saon; arXiv 2603.08397, Mar 2026) treats ASR as **conditional
transcript editing**. Per its abstract: a pretrained speech encoder produces acoustic embeddings and
an initial hypothesis; a **bidirectional LLM editor**, trained with a latent-alignment objective, refines
it with all tokens predicted in parallel; an *interleaved padding* strategy exploits the Transformer's
identity-mapping bias so that the model focuses on corrections instead of re-generating the whole
transcript. The abstract reports **5.67 % average WER at RTFx 1630** on the Open ASR Leaderboard for
NLE++, and a **27x speedup over the AR baseline** for single utterances.

IBM shipped this design as **Granite-Speech-4.1-2B-NAR** (April 2026, Apache-2.0, English, French,
German, Spanish, Portuguese). Its model card describes three parts:

| Component | Per the model card |
|---|---|
| CTC speech encoder (440M) | 16-layer Conformer, character-level CTC plus a second BPE CTC head over the LLM's ~100K vocabulary; block attention with 4 s blocks |
| Q-Former projector (160M) | downsamples concatenated hidden states of encoder layers 4, 8, 12, 16 to a 10 Hz embedding rate |
| Bidirectional LLM editor (1B, LoRA rank 128) | `granite-4.0-1b-base` with the causal mask removed |

Decoding, per the card: (1) the frozen CTC encoder produces embeddings and a draft; (2) the draft is
interleaved with insertion slots (a blank between tokens); (3) audio embeddings and the interleaved
draft are concatenated; (4) the editor predicts copy / insert / delete / replace at all positions at
once; (5) CTC greedy collapse gives the final text. No token-by-token loop, no KV cache. The card
reports RTFx ~1820 on one H100 (batch size 128, bfloat16) and, e.g., 1.29 % / 2.75 % WER on
LibriSpeech clean / other (greedy, Whisper `EnglishTextNormalizer`, scored with jiwer), and notes that
the autoregressive `granite-speech-4.1-2b` is more accurate at higher latency. It also notes the
editor is conservative: it prefers deletions to insertions, which limits hallucination but can drop
words in noise.

A related IBM direction listed on the same card is **self-speculative decoding with CTC encoder
drafts** (Saon et al., arXiv 2603.11243): keep the AR LLM decoder but let it verify a CTC draft in
parallel, accepting runs of tokens per step.

### 3.4 What NAR gives up, and why editing helps
| Decoder | Sequential passes | LM context | Typical failure |
|---|---|---|---|
| AR (Whisper, speech-LLM) | $N$ (one per token) | full left context | latency, hallucinated loops |
| CTC | 1 | none (conditional independence) | spelling, rare words, formatting |
| Mask-predict / diffusion | $K$ (fixed, small) | bidirectional, iterative | length fixed by the draft; multimodality |
| Single-pass editing | 1 encoder + 1 editor pass | bidirectional, from a pretrained LLM | can only fix what the draft roughly contains; deletions in noise |

The trend: keep CTC's single pass for *alignment and length*, borrow a pretrained LLM's knowledge for
*content*, and run the LLM bidirectionally and once.

## 4. One model for streaming and offline

Streaming used to mean a separate model. The 2026 norm is one set of weights with latency chosen at
inference time.

- **Dynamic chunk training.** WeNet's U2 (Zhang et al., 2020) trained one Conformer with randomly
  sampled chunk sizes so it can decode with any chunk at test time, plus an attention rescoring pass;
  this is the ancestor of most "unified" recipes.
- **Qwen3-ASR** (arXiv 2601.21337, Jan 2026): the technical report describes its AuT encoder with a
  *dynamic flash-attention window from 1 s to 8 s*, so the same model runs streaming inference with
  short chunks and offline inference with long context; its streaming results use 2 s chunks. Per the
  abstract the 0.6B model reaches an average time-to-first-token as low as 92 ms.
- **Nemotron 3.5 ASR** (NVIDIA, June 2026, 0.6B) *(landscape)*: cache-aware streaming with latency
  selectable between 80 ms and 1.12 s at inference time; Granite Speech 4.1 NAR's encoder uses 4 s
  block attention (model card).

### Code walkthrough: the mask that makes one model streamable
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

Train with `chunk` sampled per batch (including "infinite" = full context) and the same weights learn
to work at every latency. At inference, `chunk` becomes a deployment knob: a large window offline, a
small one for live captions. Lecture 09 measures the accuracy cost of small chunks on the toy model;
Qwen3-ASR's 1-8 s window and Nemotron's 80 ms-1.12 s settings are the same idea at scale.

## 5. Speaker-attributed, long-form ASR

Meetings and calls need *who said what, when*, over an hour, not 30 s windows of anonymous text.
The classic pipeline (VAD → ASR → separate diarization → merge by timestamps, Lecture 10) breaks at
overlaps and boundaries. 2026 systems fold speakers into the recognizer:

- **Sortformer** (Park et al., ICML 2025) trains diarization with *sort loss*: speakers are ordered by
  arrival time, which resolves the permutation problem and lets speaker supervision be attached to
  ASR tokens directly.
- **Granite-Speech-4.1-2B-Plus** extends the AR Granite model with speaker labels and word-level
  timestamps (per the Granite NAR model card, April 2026).
- **VibeVoice-ASR** (Microsoft) *(landscape)*: long-form, speaker-attributed transcription with
  timestamps; streaming open weights (1.5B / 7B) reported in September 2026.

Evaluation shifts accordingly: WER alone hides speaker errors; use concatenated minimum-permutation
WER (cpWER) or speaker-attributed WER, and report long-form results separately (the Open ASR
Leaderboard has a long-form track).

## 6. Full-duplex speech models and voice agents

A cascaded voice agent is VAD → ASR → text LLM → TTS, with an endpointer deciding when the user is
done. **Moshi** (Défossez et al., 2024) showed the alternative: one speech-text model that listens and
speaks at the same time, modelling the user's and its own audio as parallel streams, with no explicit
speaker turns. Its "Inner Monologue" predicts time-aligned text tokens before audio tokens, which,
per the abstract, also yields streaming ASR and TTS; it reports 160 ms theoretical and 200 ms
practical latency.

What this changes for ASR:
- ASR becomes **one output head** of a larger model (the text stream), evaluated on latency and
  stability as much as on WER.
- **Turn-taking prediction** (is the user pausing or done?) replaces fixed silence thresholds; the
  `Endpointer` of Lecture 09 is the baseline these models beat.
- Interruptions and backchannels ("uh-huh", "ừ") are first-class events, not noise to delete.

## 7. Massively multilingual and zero-shot languages

**Omnilingual ASR** (Meta FAIR, arXiv 2511.09690, Nov 2025) covers **1,600+ languages**, over 500 of
which had no prior ASR support, per the paper. It scales self-supervised pre-training to 7B
parameters and uses an encoder-decoder with an LLM-inspired decoder designed for zero-shot
generalization, so that a community can introduce an unserved language with only a handful of data
samples. Meta's announcement describes this as extending to new languages "with just a few in-context
examples" (paired audio-text samples, no retraining), while noting that zero-shot performance does not
yet match fully trained systems; it also reports character error rates below 10 for 78 % of the
supported languages for the 7B LLM-ASR model. Models range from 300M to 7B; CTC variants are exported
for sherpa-onnx (Lecture 15).

Two cautions: "supports 1,600 languages" means very different accuracy across them, and for a
language like Vietnamese a model trained with a few thousand hours of in-language data will usually
beat a model that saw it as one of 1,600. Measure on your language.

## 8. Reading leaderboards critically

The **Open ASR Leaderboard** (Srivastav et al., 2025; paper revised March 2026) is the reference: 86
open and proprietary systems across 12 datasets in English short-form, English long-form and
multilingual tracks, reporting WER and RTFx with a standardized protocol and open evaluation code.
Use it, but read every row with five questions:

1. **Which normalizer?** English rows use Whisper's `EnglishTextNormalizer`. A model card that scores
   with a different normalizer will differ "slightly" (the Granite NAR card says so explicitly).
   Lecture 11 shows how much normalization alone moves WER.
2. **Which RTFx?** RTFx depends on GPU, batch size, precision and implementation. Granite NAR's card
   reports RTFx ~1820 at batch 128 on an H100; your batch-1 CPU number will be orders of magnitude
   lower. The lab shows that even the *ranking* of two models can flip between CPU and GPU.
3. **Is the average hiding something?** A 5.3 % vs 5.4 % average over 8 English sets says little
   about accented, noisy, conversational or Vietnamese speech; with < ~1k utterances per set, a
   0.3-point gap is often noise (Lecture 11).
4. **Was the test set in training?** Public test sets leak into web-scale training data, and some
   model cards list them (Lecture 15's Vietnamese Zipformer lists FLEURS). Prefer held-out or
   private in-domain sets.
5. **Can you verify it?** Late-2026 coverage lists ensembles and models at ~5.0-5.4 % average WER;
   some aggregator entries could not be corroborated *(landscape)*. Trust rows you can reproduce
   with open weights and open code; `masr bench` on a 200-utterance slice is a cheap first check.

## 9. Lab

The notebook [`notebooks/16_frontier.ipynb`](../../notebooks/16_frontier.ipynb) is an empirical
"why NAR?" study. On CPU it uses `openai/whisper-tiny`; on a GPU runtime it switches to
`openai/whisper-base`. The CTC model is `facebook/wav2vec2-base-960h`.

1. Streams 20 LibriSpeech test-clean utterances (≤ 30 s) with `iter_dataset`.
2. Decodes Whisper with a **hand-written greedy loop** (`encoder_outputs` + KV cache, the model's
   suppressed tokens applied), timing the encoder pass and every decoder step; checks that the loop
   matches `generate()`.
3. Runs the CTC model (one forward pass + the repo's `greedy_decode`) on the same audio; WER for both
   with `normalize_en`.
4. Crops one utterance to 2-30 s and fits `latency = fixed + slope × x` for both models; forces 16-192
   decoder steps with and without the KV cache; plots everything (`ar_vs_ctc_latency.png`).
5. Counts sequential passes for AR, CTC, iterative (K = 4) and single-pass editing.

Equivalent CLI for the accuracy part:

```bash
masr bench -m whisper-tiny -d librispeech-test-clean --limit 20
masr bench -m hf:facebook/wav2vec2-base-960h -d librispeech-test-clean --limit 20
```

**Our runs** (Apple-silicon laptop CPU, 8 PyTorch threads, `whisper-tiny`, 2026-12-18; four runs;
results vary):

| Quantity | Value |
|---|---|
| whisper-tiny greedy WER (20 utts, 543 s) | 8.5 % |
| wav2vec2-base-960h CTC WER (same) | 4.7 % |
| Whisper encoder per utterance | ~40 ms (flat from 2 s to 30 s crops) |
| Whisper decoder per token | ~2.6-3.4 ms; ~84 tokens per utterance on average |
| Decoder share of Whisper time | ~85 % |
| 128 forced decoder steps, with / without KV cache | ~0.36-0.61 s / ~1.6-1.8 s |
| Total time, Whisper vs CTC (20 utts) | ~5.1-5.2 s vs ~7.6-15.5 s across runs |

Read the last row carefully: on a CPU at batch size 1, the 95M-parameter CTC model was *slower* than
39M-parameter whisper-tiny, whose encoder is tiny. "Fewer sequential steps" wins when per-step cost
is dominated by latency (GPUs, large decoders such as speech-LLMs), not automatically on every
device. Rerun on a GPU runtime and compare the per-token and per-second slopes.

## 10. Common pitfalls
- **Timing GPUs without synchronizing.** CUDA kernels are asynchronous; call
  `torch.cuda.synchronize()` before reading the clock (the notebook's `timed` helper does).
- **No warm-up.** The first call pays for memory allocation, kernel selection and lazy loading. Always
  discard one warm-up run.
- **Comparing models at different sizes and calling it an architecture result.** whisper-tiny vs
  wav2vec2-base differs in parameters, training data and tokenization, not just AR vs NAR.
- **Comparing a hand-written loop with `generate()` without checking outputs.** If the transcripts
  differ, you are timing different work (missing suppressed tokens, timestamps, beam search).
- **Reading a speedup without its batch size.** "27x faster" (NLE, single utterance) and "RTFx 1630"
  (leaderboard, batched) answer different questions.
- **Citing frontier numbers from secondary sources.** Go to the abstract, model card or leaderboard;
  note the date; if you cannot find the primary source, say so.

## 11. Exercises
1. ★ **Batch size changes the story.** On a GPU runtime, run Whisper `generate()` on the 20 utterances
   with batch sizes 1, 4 and 16 and compute RTFx. How does per-utterance latency change vs throughput?
   <details><summary>Hint</summary>Pad the input features to the same shape (Whisper already pads to
   30 s), pass a batch to <code>generate</code>, synchronize before timing.</details>
2. ★★ **Speculative decoding with a CTC draft.** Use the wav2vec2 transcript as a draft for Whisper:
   tokenize it with Whisper's tokenizer, run one decoder pass over prompt + draft, and accept the
   longest prefix where Whisper's argmax agrees with the draft. How many tokens per decoder pass do
   you accept on average?
   <details><summary>Hint</summary>Lowercase/uppercase and punctuation mismatches will kill acceptance;
   compare normalized tokens, or let Whisper re-emit punctuation. This is the idea behind
   arXiv 2603.11243.</details>
3. ★★ **A toy mask-predict refiner.** Train the toy Conformer-CTC (Lecture 02) for few steps so it
   still makes errors, then train a tiny bidirectional transformer that takes the CTC greedy symbols
   (with low-confidence ones replaced by a `[MASK]` id) plus the encoder output and predicts the
   symbols. Compare symbol error rate after 1, 2 and 4 refinement iterations.
   <details><summary>Hint</summary>Use the CTC frame posteriors to get one confidence per emitted
   symbol (max probability over its frames); keep the length fixed to the draft length, like Mask CTC.
   </details>
4. ★★ **Unified streaming on the toy model.** Train `ConformerCTC` with `chunk_size` sampled per
   batch from {2, 4, 8, None} and evaluate it at each fixed chunk size. Compare with models trained
   at a single chunk size.
   <details><summary>Hint</summary>Set <code>model.chunk_size</code> before each forward pass; the
   convolution's causal padding is fixed at construction, so build the model with a chunk size.
   </details>
5. ★★★ **Reproduce a leaderboard row.** Pick one model from this lecture with open weights that runs
   on your hardware, run `masr bench` on 200 utterances of LibriSpeech test-clean and test-other, and
   write up the gap to the model card / leaderboard number: normalizer, data slice, decoding settings,
   precision.
   <details><summary>Hint</summary>Start with something small (Parakeet, Granite NAR on a GPU, or
   whisper-large-v3-turbo). Remember the registered LibriSpeech mirror is sorted longest-first, so a
   200-utterance slice is biased towards long utterances.</details>
6. ★★ **Read one paper properly.** Choose NLE or MDM-ASR. From the full paper, extract: the baseline,
   the datasets, the decoding settings, the hardware for speed numbers, and one ablation. One page.

## 12. Check your understanding
1. Why does an AR decoder's latency grow with the number of output tokens even with a KV cache?
2. Batching gives a server high RTFx. Why doesn't it remove the latency problem for one user?
3. What assumption makes CTC fast, and what does it cost?
4. How does a single-pass editor (NLE / Granite NAR) know where it may insert a token?
5. What does a dynamic attention window (Qwen3-ASR's 1-8 s) buy compared with training separate streaming and offline models?
6. Name two reasons a leaderboard WER may not transfer to your data.

<details><summary>Answers</summary>

1. Each new token needs one decoder forward pass that depends on the previous token, so $N$ tokens
   need $N$ sequential passes; the cache only makes each pass cheaper (no re-processing of the prefix).
2. Batching amortizes weight reads across utterances (throughput), but each utterance still needs its
   own $N$ sequential steps, so its latency is unchanged or worse (it waits for the batch).
3. Conditional independence of frame labels given the audio: all frames are predicted in parallel in
   one pass, but there is no modelling of dependencies between output tokens (no internal LM), which
   hurts spelling, rare words and formatting.
4. The draft is interleaved with insertion slots (blank tokens between draft tokens); the editor can
   fill a slot (insert), keep a token (copy), change it (replace) or blank it (delete), and CTC collapse
   produces the final sequence.
5. One set of weights that serves both modes, with latency chosen at inference: no duplicated
   training, no accuracy gap between two separately trained models, one deployment.
6. Different text normalization; different domain/acoustics/language; test-set contamination; RTFx
   measured at a batch size or on hardware you don't have; small test sets where gaps are noise.
</details>

## 13. Further reading
- ⭐ Dekel, A., Thomas, S., Fukada, T., Saon, G. (2026). *NLE: Non-autoregressive LLM-based ASR by Transcript Editing.* arXiv. https://arxiv.org/abs/2603.08397
- ⭐ Srivastav, V., Zheng, S., Bezzam, E., Le Bihan, E., Koluguri, N. R., Żelasko, P., Majumdar, S., Moumen, A., et al. (2025). *Open ASR Leaderboard: Towards Reproducible and Transparent Multilingual and Long-Form Speech Recognition Evaluation.* arXiv. https://arxiv.org/abs/2510.06961 · leaderboard: https://huggingface.co/spaces/hf-audio/open_asr_leaderboard
- Yen, H., Ku, P.-J., Jukić, A., Siniscalchi, S. M. (2026). *MDM-ASR: Bridging Accuracy and Efficiency in ASR with Diffusion-Based Non-Autoregressive Decoding.* arXiv (submitted to Interspeech 2026). https://arxiv.org/abs/2602.18952
- IBM (2026). *Granite-Speech-4.1-2B-NAR* model card. https://huggingface.co/ibm-granite/granite-speech-4.1-2b-nar
- Saon, G., Thomas, S., Fukuda, T., Nagano, T., Dekel, A., Lastras, L. (2026). *Self-Speculative Decoding for LLM-based ASR with CTC Encoder Drafts.* arXiv. https://arxiv.org/abs/2603.11243
- Higuchi, Y., Watanabe, S., Chen, N., Ogawa, T., Kobayashi, T. (2020). *Mask CTC: Non-Autoregressive End-to-End ASR with CTC and Mask Predict.* Interspeech 2020. https://arxiv.org/abs/2005.08700
- Ghazvininejad, M., Levy, O., Liu, Y., Zettlemoyer, L. (2019). *Mask-Predict: Parallel Decoding of Conditional Masked Language Models.* EMNLP 2019. https://arxiv.org/abs/1904.09324
- Zhang, B., Wu, D., Yao, Z., Wang, X., Yu, F., Yang, C., et al. (2020). *Unified Streaming and Non-streaming Two-pass End-to-end Model for Speech Recognition.* arXiv. https://arxiv.org/abs/2012.05481
- Shi, X., Wang, X., Guo, Z., et al. (2026). *Qwen3-ASR Technical Report.* arXiv. https://arxiv.org/abs/2601.21337
- Park, T., Medennikov, I., Dhawan, K., Wang, W., Huang, H., Koluguri, N. R., et al. (2025). *Sortformer: A Novel Approach for Permutation-Resolved Speaker Supervision in Speech-to-Text Systems.* ICML 2025. https://arxiv.org/abs/2409.06656
- Défossez, A., Mazaré, L., Orsini, M., Royer, A., Pérez, P., Jégou, H., Grave, E., Zeghidour, N. (2024). *Moshi: a speech-text foundation model for real-time dialogue.* arXiv. https://arxiv.org/abs/2410.00037
- Omnilingual ASR team, Keren, G., Kozhevnikov, A., et al. (2025). *Omnilingual ASR: Open-Source Multilingual Speech Recognition for 1600+ Languages.* arXiv. https://arxiv.org/abs/2511.09690 · announcement: https://ai.meta.com/blog/omnilingual-asr-advancing-automatic-speech-recognition/
- Radford, A., Kim, J. W., Xu, T., Brockman, G., McLeavey, C., Sutskever, I. (2022). *Robust Speech Recognition via Large-Scale Weak Supervision* (Whisper). arXiv. https://arxiv.org/abs/2212.04356

## Vietnamese corner
- **NAR frontier models are not Vietnamese yet.** Granite Speech 4.1 NAR covers English, French,
  German, Spanish and Portuguese (model card). For Vietnamese today, the fast path is still CTC /
  transducer models (Zipformer, Lecture 15) and the accurate path a multilingual AED or speech-LLM
  (Qwen3-ASR lists Vietnamese in its README; PhoWhisper; Whisper turbo).
- **Editing on top of a Vietnamese CTC draft is a natural project:** a syllable-level CTC model gives
  monotonic, diacritic-bearing drafts; an editor with a Vietnamese-capable LLM could fix tone marks
  and loanwords ("SPRING BOOK" → "Springboks") that acoustic models get wrong. Evaluate with
  `normalize_vi` and report CER as well as WER, since a wrong tone mark is a whole-syllable WER error.
- **Token counts are often higher for Vietnamese** in English-centric byte-level BPE vocabularies
  (a letter like "ệ" is 3 bytes in UTF-8 and may not be merged into common tokens), so $N$ in §2, and
  AR latency, can grow faster than for English at the same speaking rate. Count tokens per second on FLEURS-vi with your model's tokenizer before you
  budget latency.
- **Massively multilingual ≠ good Vietnamese.** Measure Omnilingual-style models against a dedicated
  Vietnamese model on `fleurs-vi` and on your own audio before choosing.

← [Lecture 15](../15_edge/README.md) · [Course index](../README.md)
