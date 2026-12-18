# Lecture 04 · Attention encoder-decoder (AED) & Whisper

> **Level** intermediate · **Time** ~3 h (reading + lab) ·
> **Prerequisites** Lecture 01, 02, 03 · **Runtime** GPU (T4 is enough; CPU works with whisper-tiny) ·
> _Last updated: 2026-12-18 22:50 (GMT+7)_

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/04_aed_whisper.ipynb)

**Code:** backends `hf`, `faster_whisper` in [`backends/engines.py`](../../src/modern_asr/backends/engines.py) ·
[`streaming/vad.py`](../../src/modern_asr/streaming/vad.py) · [`bench/runner.py`](../../src/modern_asr/bench/runner.py)

## Learning objectives
- **Write down** the AED factorization $p(y \mid x) = \prod_u p(y_u \mid y_{<u}, x)$ and explain
  what cross-attention computes and why it removes CTC's independence assumption.
- **Decode** a Whisper token sequence by hand: start-of-transcript, language, task, timestamp and
  prompt tokens.
- **Run** language identification, greedy and beam search, timestamped decoding and prompting with
  `transformers`' `WhisperForConditionalGeneration`.
- **Compare** sequential and chunked long-form transcription by WER and wall time.
- **Reproduce** a hallucination on silence or noise and **mitigate** it with a VAD gate and
  Whisper's own no-speech heuristics.
- **Explain** why Whisper large-v3-turbo and Distil-Whisper shrink the *decoder*, and where
  PhoWhisper fits for Vietnamese.

## 1. Motivation

CTC (Lecture 02) predicts one distribution per frame, independently given the encoder. That makes
it fast and monotonic, but it has no notion of "what did I just write?": spelling, punctuation and
casing must be squeezed into per-frame decisions, and a language model has to be bolted on at
decoding time (Lecture 06).

An **attention encoder-decoder** drops the frame-synchronous output entirely. An encoder (Lecture 03)
turns audio into a sequence of vectors; an autoregressive decoder writes the transcript token by
token and, at each step, *looks back* at whichever encoder frames it needs. This one change gives:

- an **implicit language model** (the decoder conditions on all previous tokens),
- **free-form output**: punctuation, casing, numbers, translation, special control tokens,
- **multitask control by prompting**: Whisper selects language, task and timestamps with tokens.

It also brings the costs this lecture spends most of its time on: sequential decoding latency,
no built-in monotonic alignment, and hallucinations when the audio does not constrain the decoder.

## 2. The AED model

### 2.1 Factorization and training

$$
p(y \mid x) = \prod_{u=1}^{U+1} p(y_u \mid y_{<u}, \; h), \qquad h = \mathrm{Encoder}(x),
$$

with $y_{U+1} = \texttt{<eos>}$. Training is **teacher forcing**: feed the reference prefix
$y_{<u}$, predict $y_u$, minimize cross-entropy (often with label smoothing). No alignment is
needed and no lattice is summed over: the decoder *learns* where to look.

### 2.2 Cross-attention

Each decoder layer has three sub-layers: causal self-attention over the tokens so far,
**cross-attention** to the encoder output, and an FFN. In cross-attention the queries come from the
decoder state $s_u$ and the keys/values from the encoder:

$$
\mathrm{CrossAttn}(s_u, h) = \mathrm{softmax}\!\left(\frac{(s_u W_Q)(h W_K)^\top}{\sqrt{d_h}}\right) h W_V .
$$

The attention weights over encoder frames act as a soft, learned alignment. Nothing forces them
to move monotonically forward in time, which is both a strength (reordering for translation) and
a weakness (the decoder can skip or repeat audio).

```mermaid
flowchart LR
    X[log-mel, 30 s] --> E[Encoder<br/>conv stem + N Transformer blocks]
    E -->|K, V| CA
    subgraph Decoder layer ×M
        SA[causal self-attention] --> CA[cross-attention] --> FF[FFN]
    end
    T["tokens so far: <|sot|> <|vi|> <|transcribe|> ..."] --> SA
    FF --> P["p(next token)"]
```

### 2.3 Decoding

- **Greedy**: take the arg-max token at every step. One decoder call per output token.
- **Beam search**: keep the $B$ best prefixes by total log-probability. Whisper's long-form recipe
  uses beam size 5. Raw log-probability favors short outputs, so scores are usually length
  normalized.
- With a **KV cache**, each new token costs one decoder pass over a single position; the
  cross-attention keys/values over the encoder frames are computed once per window.

### 2.4 AED vs CTC vs transducer

| | CTC (L02) | Transducer (L05) | AED (this lecture) |
|---|---|---|---|
| output dependence | independent per frame | label history (predictor) | full history + soft alignment |
| alignment | monotonic | monotonic | none enforced |
| streaming | natural | natural | hard (needs chunked / re-decoding tricks) |
| decoding cost | one pass, parallel | ≈ T + U small joint calls | U sequential full decoder calls |
| typical failure | spelling errors | rare-word errors | hallucination, repetition, skipped audio |

## 3. Whisper

### 3.1 Architecture and sizes

Whisper (Radford et al., 2023) is a plain pre-norm Transformer encoder-decoder trained on 680,000
hours of weakly supervised audio (per the paper). Input is always **30 seconds**: 80-bin log-mels
(128 bins for large-v3), 3000 frames at 10 ms, reduced by a 2-layer conv stem (second conv stride 2)
to **1500 encoder positions of 20 ms**. Shorter audio is padded; longer audio must be windowed
(§5).

| Model | Layers (enc / dec) | Width | Heads | Params (paper / model card) |
|---|---|---|---|---|
| tiny | 4 / 4 | 384 | 6 | 39M |
| base | 6 / 6 | 512 | 8 | 74M |
| small | 12 / 12 | 768 | 12 | 244M |
| medium | 24 / 24 | 1024 | 16 | 769M |
| large (v1-v3) | 32 / 32 | 1280 | 20 | 1550M |
| large-v3-turbo | 32 / **4** | 1280 | 20 | 809M |

large-v3 (model card) uses 128 mel bins and adds a Cantonese language token; it was trained on
1M hours of weakly labeled and 4M hours of pseudo-labeled audio (per the model card). The notebook
reads these numbers from each checkpoint's `config.json` rather than trusting this table.

### 3.2 The token format

Whisper is multitask because the *decoder prompt* says what to do:

```
[<|startofprev|> previous text ...]           optional prompt / context
<|startoftranscript|> <|vi|> <|transcribe|> <|notimestamps|>  text tokens ... <|endoftext|>
                      language   task        timestamps off
```

| Token | Role |
|---|---|
| `<|startoftranscript|>` (SOT) | begins the decoder prompt |
| `<|en|>`, `<|vi|>`, … | language: forced if known, otherwise predicted (language ID) |
| `<|transcribe|>` / `<|translate|>` | same-language transcript, or translation to English |
| `<|notimestamps|>` | plain text; omit it to get timestamp tokens |
| `<|0.00|>` … `<|30.00|>` | 1501 timestamp tokens, 20 ms apart, relative to the window start |
| `<|nospeech|>` (`<|nocaptions|>` in older vocabularies) | its probability at the SOT position is the "no speech" score |
| `<|startofprev|>` | precedes previous-window text or a user prompt |
| `<|endoftext|>` | end of transcript |

With timestamps on, a segment looks like `<|0.00|> Xin chào các bạn.<|1.84|><|1.84|> Hôm nay ...`.
Decoding enforces rules on them (from the reference implementation): timestamps come in pairs
(start, end) and never decrease, the first one must be near the window start, and if the total
probability of all timestamp tokens beats every text token, a timestamp is emitted.

### 3.3 Language identification

Language ID is just one decoding step: feed `<|startoftranscript|>`, read the logits at that
position, keep only language tokens, softmax:

$$
p(\ell \mid x) = \mathrm{softmax}_{\ell \in \mathcal{L}}\big(z_\ell\big), \qquad z = \mathrm{Decoder}(\texttt{<|sot|>}, h).
$$

`transformers` wraps this as `model.detect_language(input_features)` (returns language token ids).
Errors are common on short or noisy clips and between close languages; when you know the
language, **force it** (`language="vi"`).

### 3.4 Prompting

`prompt_ids = processor.get_prompt_ids(text)` prepends `<|startofprev|> text` to the decoder
prompt. Whisper was trained with previous-window text in that slot, so a prompt acts as context:
it can fix the spelling of names and jargon, or nudge style (punctuation, casing). The reference
implementation keeps at most 223 prompt tokens (about half of the 448-token decoder context). Prompts
can also hurt: an irrelevant or wrong prompt biases the decoder towards copying it.

### 3.5 Code walkthrough: the `hf` backend

```python
# src/modern_asr/backends/engines.py  (HFTranscriber)
        device = pick_device(options.pop("device", None))
        dtype = torch.float16 if device == "cuda" else torch.float32
        kwargs: dict[str, Any] = {"model": model_id, "device": device, "dtype": dtype}
        ...
        if options.get("chunk_length_s"):
            kwargs["chunk_length_s"] = options["chunk_length_s"]
        self.pipe = pipeline("automatic-speech-recognition", **kwargs)
        self.is_whisper = "whisper" in self.pipe.model.config.model_type

    def _run(self, audio: np.ndarray, language: str | None) -> Transcript:
        call: dict[str, Any] = {}
        if self.is_whisper:
            gen: dict[str, Any] = {"task": "transcribe"}
            if language:
                gen["language"] = language
            call["generate_kwargs"] = gen
            call["return_timestamps"] = self.options.get(
                "return_timestamps", audio.size > 30 * 16_000
            )
        out = self.pipe({"raw": audio, "sampling_rate": self.sample_rate}, **call)
```

- fp16 on GPU, fp32 on CPU (fp16 matmuls on CPU are slow or unsupported).
- `language` and `task` become the forced decoder prompt (`<|vi|><|transcribe|>`).
- **No `chunk_length_s` → sequential long-form.** For audio longer than 30 s the pipeline extracts
  features with `truncation=False` and lets `generate` slide over the windows, which requires
  `return_timestamps=True` (hence the default above).
- **`chunk_length_s=30` → chunked long-form** (§5.2).

The same switches through the CLI: `masr transcribe file.wav -m whisper-large-v3-turbo -l vi`.

## 4. Timestamps

Segment timestamps come from the timestamp tokens (§3.2) and are quantized to 20 ms, but their
*accuracy* is much coarser: the decoder predicts them like any other token, and they drift on
long silences. For word-level times, `transformers` can derive token timestamps from
cross-attention weights with dynamic time warping (`return_token_timestamps=True`, or
`return_timestamps="word"` in the pipeline); for precise word boundaries use forced alignment
with a CTC model (Lecture 10).

## 5. Long-form audio

### 5.1 Sequential (the reference algorithm)

Transcribe 30 s with timestamps; move the window to the **last complete timestamp**; feed the
previous text as a prompt; repeat. The Whisper paper adds heuristics that make it robust
(defaults of the reference `transcribe()`):

- beam search with 5 beams,
- **temperature fallback**: if the output's gzip **compression ratio > 2.4** (repetition) or its
  **average log-probability < −1**, re-decode at temperature 0.2, 0.4, … 1.0,
- **no-speech skip**: if $p(\texttt{<|nospeech|>}) > 0.6$ *and* the average log-probability is
  below −1, emit nothing for this window,
- condition on previous text only while the temperature is low.

Best quality and true segment boundaries, but inherently sequential per file.

### 5.2 Chunked (batched)

Cut the audio into overlapping 30 s chunks (`chunk_length_s=30`, with a stride on each side),
transcribe all chunks **in parallel as one batch**, then merge the overlapping texts. Much faster on
a GPU for a single long file, but each chunk is decoded without the previous text, and words cut
at chunk edges must be recovered by the stitching.

| | sequential | chunked |
|---|---|---|
| parallelism inside one file | none | full (batch of chunks) |
| context across windows | previous text as prompt | none |
| boundary errors | rare (window starts at a timestamp) | possible at stitch points |
| hallucination heuristics | yes (fallback, no-speech) | per chunk only |
| use when | quality matters, offline | latency/throughput matters |

A third, popular option: **VAD-first segmentation** (cut at silences with a VAD, then batch the
segments), as in WhisperX (Bain et al., 2023). It removes most silence-induced hallucinations at the
same time. Lecture 10 covers it.

## 6. Turbo and distillation: shrink the decoder

The encoder runs **once per 30 s window**; the decoder runs **once per output token**,
sequentially. A window of fluent speech holds on the order of a hundred tokens, so for large models
the decoder dominates latency, and it is memory-bandwidth bound (small matrix-vector products per
step). Two ways to cut it:

- **large-v3-turbo**: per the model card, "the exact same model, except that the number of decoding
  layers have reduced from 32 to 4", then fine-tuned; 809M parameters instead of 1550M, "way faster,
  at the expense of a minor quality degradation".
- **Distil-Whisper** (Gandhi et al., 2023): keep the encoder, initialize a 2-layer decoder from the
  teacher, train it on large-scale pseudo-labels with a WER-based filter. The abstract reports 5.8x
  faster, 51% fewer parameters, within 1% WER of the teacher on out-of-distribution data, and use as
  a draft model for **speculative decoding** with a 2x speed-up.

The same theme returns in Lecture 13 (quantization) and Lecture 16 (non-autoregressive decoding).

## 7. Hallucinations and their mitigations

Because the decoder is a language model, it will happily produce fluent text that is not in the
audio, most often on **silence, music or noise** (classic outputs: "Thank you.", "Thanks for
watching!", subtitle credits learned from web data), and as **repetition loops** on long or
unclear audio. Koenecke et al. (2024) document real-world harms of such hallucinations.

| Mitigation | Catches | Cost |
|---|---|---|
| VAD gate before ASR (energy VAD, Silero, TEN, MarbleNet) | silence, many noise-only windows | can clip soft speech |
| `no_speech_threshold` + `logprob_threshold` | non-speech windows the model itself recognizes | needs both thresholds |
| `compression_ratio_threshold` + temperature fallback | repetition loops | extra decoding passes |
| `condition_on_prev_tokens=False` / no prompt | error propagation across windows | less context |
| beam search instead of sampling | some low-probability garbage | slower |
| `max_new_tokens` cap | runaway loops | truncates genuinely long text |

### Code walkthrough: an energy gate with `EnergyVAD`

```python
# src/modern_asr/streaming/vad.py
@dataclass
class EnergyVAD:
    sample_rate: int = 16_000
    frame_ms: int = 30
    threshold_db: float = -40.0  # dBFS; speech is usually -30..-10 dBFS, room noise < -50

    def speech_frames(self, audio: np.ndarray) -> np.ndarray:
        n = audio.size // self.frame_len
        if n == 0:
            return np.zeros(0, dtype=bool)
        frames = audio[: n * self.frame_len].reshape(n, self.frame_len)
        rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
        return 20.0 * np.log10(np.maximum(rms, 1e-10)) > self.threshold_db
```

The notebook skips ASR when fewer than 5% of 30 ms frames are above −40 dBFS. This catches
digital silence and quiet hiss, but **not** loud noise or music, which is exactly where a neural
VAD earns its keep. In our CPU test run with whisper-tiny, 10 s of digital silence was transcribed
as "you" (and as a fluent Vietnamese sentence with `language="vi"`), and quiet hiss still became
"Thank you." with Whisper's thresholds enabled: the no-speech skip also needs a *low* average
log-probability, and a confident hallucination does not have one. The gate removed both.

## 8. Lab

The notebook [`notebooks/04_aed_whisper.ipynb`](../../notebooks/04_aed_whisper.ipynb) runs on a free
Colab T4 in well under 10 minutes; on CPU it automatically restricts itself to whisper-tiny.
Downloads: whisper-tiny (~150 MB), plus on GPU large-v3-turbo (~1.6 GB) and the gated
`vinai/PhoWhisper-small` (~1 GB, skipped without a Hugging Face token); 20 FLEURS-vi and 8
LibriSpeech utterances are streamed.

1. **Anatomy**: load `openai/whisper-tiny` with `WhisperProcessor` / `WhisperForConditionalGeneration`;
   print shapes (3000 mel frames → 1500 encoder positions) and parameter split encoder vs decoder;
   compare `config.json` of tiny, large-v3 and large-v3-turbo.
2. **Tokens**: ids of the special tokens; the full token sequence of a generated transcript.
3. **Language ID**: top-5 language probabilities for an English and a Vietnamese clip.
4. **Greedy vs beam** (`num_beams=5`): WER and time on 8 LibriSpeech utterances.
5. **Timestamps** (`return_timestamps=True`) and **prompting** (`prompt_ids`).
6. **Long-form**: ~1 minute of concatenated FLEURS-vi, sequential vs chunked via
   `load_backend(..., chunk_length_s=30)`.
7. **Hallucinations**: silence, quiet hiss, loud noise, with and without an `EnergyVAD` gate, plus the
   no-speech probability.
8. **Model comparison on Vietnamese**: whisper-tiny vs large-v3-turbo vs PhoWhisper-small on 20
   FLEURS-vi utterances (normalized WER/CER and RTFx). This repo measured whisper-tiny at 72% WER on
   20 FLEURS-vi utterances on CPU (`configs/models.yaml` / style guide); the larger models are much
   better, but measure rather than assume.

Equivalent CLI:

```bash
masr transcribe sample.wav -m whisper-large-v3-turbo -l vi
masr bench -m whisper-tiny -d librispeech-test-clean --limit 100
masr bench -m whisper-large-v3-turbo -d fleurs-vi --limit 200
masr bench -m phowhisper-large -d fleurs-vi --limit 200     # gated: accept the terms on the Hub first
```

## 9. Common pitfalls

- **Not forcing the language.** Auto-detection on a short Vietnamese clip may pick another
  language and then *translate or transliterate*. Symptom: fluent output in the wrong language or
  script.
- **Audio > 30 s without timestamps.** `generate` raises an error for long-form input with
  `return_timestamps=False`; a hand-rolled `processor(audio)` call *truncates* to 30 s by default
  and silently drops the rest. Symptom: transcripts that stop mid-file.
- **Wrong sample rate.** Whisper expects 16 kHz; 44.1 kHz audio passed as 16 kHz sounds slowed
  down ×2.76 to the model. Always resample (`modern_asr.audio.load_audio`).
- **fp16 inputs vs fp32 model** (or the reverse): cast `input_features` to `model.dtype`.
- **Scoring raw text.** Whisper outputs punctuation and casing; FLEURS references are lowercase
  without punctuation. Normalize both sides (`modern_asr.text.normalize`, Lecture 11) or the WER is
  meaningless.
- **Setting `no_speech_threshold` alone.** The reference recipe skips a window only when the
  no-speech probability is high *and* the average log-probability is low; in `transformers`, pass
  `logprob_threshold` together with `no_speech_threshold` so the same combined rule applies.
- **Prompt leakage.** Depending on the library version, decoded text may include the prompt; strip
  it before scoring.
- **Gated checkpoints.** PhoWhisper requires accepting terms on the Hub and a token; a 401 error is
  not a bug in your code.

## 10. Exercises

1. ★ Feed 10 s of silence and 10 s of white noise to whisper-tiny with and without the energy
   gate. What comes out? Repeat with `language="vi"`.
2. ★ Plot language-ID probability of `<|vi|>` as a function of clip length (0.5 s to 10 s) for one
   FLEURS-vi utterance.
   <details><summary>Hint</summary>Crop the waveform before the feature extractor; the processor
   pads it back to 30 s, so the model still sees 1500 frames, mostly padding.</details>
3. ★★ Compare sequential vs chunked long-form decoding on a 20-minute podcast: WER and wall time.
   Then add VAD-first segmentation with `EnergyVAD` and compare again.
4. ★★ Use a prompt containing rare Vietnamese names (e.g. place names from the reference). Does
   recall of those names improve? Does WER elsewhere change? Try an *unrelated* prompt too.
5. ★★ Implement Whisper's temperature fallback yourself: decode greedily, compute the gzip
   compression ratio and the average log-probability (`output_scores=True`), and re-decode with
   sampling when a threshold is crossed.
   <details><summary>Hint</summary>`len(text.encode()) / len(zlib.compress(text.encode()))`;
   repetition loops compress very well, so their ratio is high.</details>
6. ★★★ Measure encoder vs decoder time separately for large-v3 and large-v3-turbo (time
   `model.model.encoder(...)` alone, then `generate` with precomputed `encoder_outputs`). How does
   the ratio change with the number of output tokens?

## 11. Check your understanding

1. What does cross-attention give the decoder that CTC's output layer does not have?
2. Write the decoder prompt Whisper uses to transcribe Vietnamese without timestamps.
3. Why does Whisper turbo keep all 32 encoder layers but cut the decoder to 4?
4. Name two differences between sequential and chunked long-form decoding.
5. Why can an energy VAD not protect against hallucinations on music?
6. What two conditions trigger the no-speech skip in Whisper's reference long-form algorithm?

<details><summary>Answers</summary>

1. Conditioning on the full token history *and* a content-dependent, learned view of the whole
   encoder output at each step (no frame-synchronous independence assumption).
2. `<|startoftranscript|><|vi|><|transcribe|><|notimestamps|>`.
3. The encoder runs once per 30 s window and is parallel; the decoder runs once per token,
   sequentially, so its depth multiplies latency. Cutting decoder depth buys most of the speed for a
   small accuracy loss.
4. Sequential slides the window to the last timestamp and conditions on previous text, one window
   at a time; chunked decodes overlapping fixed chunks in parallel without cross-window context and
   stitches the overlaps.
5. Music is loud: its frame energy exceeds the threshold, so the gate passes it to the model.
   Distinguishing speech from music needs a model of speech (neural VAD).
6. $p(\texttt{<|nospeech|>}) >$ `no_speech_threshold` (0.6) **and** average log-probability $<$
   `logprob_threshold` (−1.0).

</details>

## 12. Further reading

- ⭐ Radford, A., Kim, J. W., Xu, T., Brockman, G., McLeavey, C., Sutskever, I. (2023). *Robust
  Speech Recognition via Large-Scale Weak Supervision*. ICML 2023.
  [arXiv:2212.04356](https://arxiv.org/abs/2212.04356)
- ⭐ Chan, W., Jaitly, N., Le, Q., Vinyals, O. (2016). *Listen, Attend and Spell*. ICASSP 2016.
  [arXiv:1508.01211](https://arxiv.org/abs/1508.01211)
- Chorowski, J., Bahdanau, D., Serdyuk, D., Cho, K., Bengio, Y. (2015). *Attention-Based Models for
  Speech Recognition*. NeurIPS 2015. [arXiv:1506.07503](https://arxiv.org/abs/1506.07503)
- Watanabe, S., Hori, T., Kim, S., Hershey, J. R., Hayashi, T. (2017). *Hybrid CTC/Attention
  Architecture for End-to-End Speech Recognition*. IEEE JSTSP 11(8).
- Gandhi, S., von Platen, P., Rush, A. M. (2023). *Distil-Whisper: Robust Knowledge Distillation via
  Large-Scale Pseudo Labelling*. [arXiv:2311.00430](https://arxiv.org/abs/2311.00430)
- Bain, M., Huh, J., Han, T., Zisserman, A. (2023). *WhisperX: Time-Accurate Speech Transcription of
  Long-Form Audio*. Interspeech 2023. [arXiv:2303.00747](https://arxiv.org/abs/2303.00747)
- Koenecke, A., Choi, A. S. G., Mei, K. X., Schellmann, H., Sloane, M. (2024). *Careless Whisper:
  Speech-to-Text Hallucination Harms*. FAccT 2024. [arXiv:2402.08021](https://arxiv.org/abs/2402.08021)
- Le, T.-T., Nguyen, L. T., Nguyen, D. Q. (2024). *PhoWhisper: Automatic Speech Recognition for
  Vietnamese*. ICLR 2024 Tiny Papers. [arXiv:2406.02555](https://arxiv.org/abs/2406.02555)
- Model cards: [openai/whisper-large-v3](https://huggingface.co/openai/whisper-large-v3),
  [openai/whisper-large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo),
  [vinai/PhoWhisper-large](https://huggingface.co/vinai/PhoWhisper-large);
  `transformers` [Whisper docs](https://huggingface.co/docs/transformers/model_doc/whisper).

## Vietnamese corner

- **PhoWhisper** (Le et al., 2024) fine-tunes Whisper in five sizes on an 844-hour Vietnamese
  dataset covering diverse accents. It is a strong baseline to beat for Vietnamese; the checkpoints
  are gated on the Hub (accept the terms, then use a token).
- **Force `<|vi|>`**. Multilingual Whisper models sometimes detect short Vietnamese clips as another
  language; forcing the language avoids accidental translation.
- **Tone marks and normalization**. Whisper's byte-level BPE often splits accented syllables into
  several tokens, so Vietnamese transcripts tend to need more decoder steps per word than English
  (the notebook measures it: 1.15 tokens per word on 8 LibriSpeech references vs 1.64 on 20
  FLEURS-vi references in our run). Outputs also mix tone-placement conventions ("hoà" vs "hòa"); `normalize_vi` maps both
  to one style before scoring (Lecture 11).
- **Data**: FLEURS-vi references are lowercase without punctuation, in the old tone style; always
  normalize. See [docs/vietnamese.md](../../docs/vietnamese.md) for other datasets.
- **Hallucinations in Vietnamese**: on silence, multilingual Whisper may output text in another
  language or a stock phrase; a VAD gate is even more important when the language is forced.

← [Lecture 03](../03_encoders/README.md) · [Course index](../README.md) · [Lecture 05](../05_transducers/README.md) →
