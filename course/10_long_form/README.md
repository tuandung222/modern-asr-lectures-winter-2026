# Lecture 10 · Long-form audio, timestamps, forced alignment and diarization

> **Level** intermediate · **Time** ~3 h (reading + lab) ·
> **Prerequisites** Lecture 02, 04, 09 · **Runtime** GPU (T4 is enough; CPU works with whisper-tiny) · _Last updated: 2026-12-18 23:16 (GMT+7)_

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/10_long_form.ipynb)

**Code:** [`backends/engines.py`](../../src/modern_asr/backends/engines.py) (`HFTranscriber` long-form switch) ·
[`streaming/vad.py`](../../src/modern_asr/streaming/vad.py) (`EnergyVAD`) ·
[`losses/ctc.py`](../../src/modern_asr/losses/ctc.py) (the CTC lattice we turn into an aligner)

## Learning objectives
- **Explain** why a model trained on ≤ 30 s utterances fails on a one-hour recording, and the three
  families of fixes: segmentation, chunk + stitch, long-context models.
- **Implement** VAD-based "cut & merge" segmentation and compare it with fixed windows, the chunked
  `transformers` pipeline and Whisper's sequential long-form decoding (WER and wall time).
- **List** where timestamps come from (CTC spikes, TDT durations, Whisper timestamp tokens,
  cross-attention DTW, forced aligners) and how precise each one is.
- **Derive** CTC forced alignment as Viterbi over the CTC lattice and implement it from scratch.
- **Describe** a diarization pipeline (who spoke when), its metric (DER), and how to attach speakers to words.

## 1. Motivation

Benchmarks are made of short utterances (LibriSpeech test-clean: 5.4 h in 2,620 utterances, about 7 s
each); real audio is meetings, lectures, podcasts, call-center recordings, from minutes to hours. Three things break
when we go long:

1. **Context windows.** Whisper's encoder sees exactly 30 s (shorter inputs are padded, longer ones must
   be split). Self-attention encoders trained on short utterances cost $O(T^2)$ in memory and often
   degrade on lengths they never saw.
2. **Boundaries.** Any split can cut a word in half and drop the decoder's context across the cut.
3. **Silence and music.** Autoregressive decoders fed non-speech tend to *hallucinate* (repeat the
   previous sentence, invent "Thank you for watching"). Long recordings contain a lot of non-speech.

On top of the text, long-form users want **timestamps** (subtitles, search, navigation) and **speaker
labels** (meetings). Lecture 09 taught us VAD for streaming; here we use it offline, then add alignment
and diarization.

## 2. Segmentation: decide where to cut

```mermaid
flowchart LR
    A[recording] --> B{strategy}
    B --> C[fixed windows<br/>every 30 s]
    B --> D[VAD: speech regions] --> E[cut in pauses,<br/>merge to ≤ 30 s]
    B --> F[overlapping windows<br/>+ stitch]
    B --> G[sequential: seek to<br/>last timestamp]
    C & E & F & G --> H[transcribe segments] --> I[join text + timestamps]
```

**Fixed windows** are trivial and parallel but cut through words. **VAD cut & merge** finds pauses,
then merges neighbouring speech regions greedily into segments no longer than the model's window
(WhisperX does this with a neural VAD before batched Whisper decoding; Bain et al., 2023). Segments
are independent, so they can be batched; each starts and ends in a pause. Cost: the decoder loses the
previous segment's text as context, and a pause-free stretch longer than the window still needs a
hard cut.

The VAD is the same frame-level decision as in Lecture 09. The lab places candidate cuts in the middle
of every pause ≥ 0.3 s and grows each segment to the last cut that keeps it ≤ 28 s.

#### Code walkthrough: the energy VAD reused offline

```python
# src/modern_asr/streaming/vad.py
def speech_frames(self, audio: np.ndarray) -> np.ndarray:
    n = audio.size // self.frame_len
    if n == 0:
        return np.zeros(0, dtype=bool)
    frames = audio[: n * self.frame_len].reshape(n, self.frame_len)
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
    return 20.0 * np.log10(np.maximum(rms, 1e-10)) > self.threshold_db
```

- One boolean per 30 ms frame; runs of `False` are pauses. Offline we can look at the whole file, so
  we cut in the *middle* of a pause (keeps a little silence on both sides of each segment) instead of
  waiting for an endpoint timeout.
- An energy VAD is fine for clean read speech (the lab). For real recordings use a neural VAD
  (Silero VAD, pyannote segmentation), otherwise music and noise become "speech" and get hallucinated on.

**Long-context models** avoid most of this: FastConformer encoders with limited-context (local)
attention can take long inputs in one pass, and several 2026 speech-LLMs advertise long-form modes
(see the model cards of Granite Speech 4.1, Qwen3-ASR, VibeVoice-ASR; [landscape](../../docs/landscape-2026.md)).
Even then, memory grows with length and a VAD pass is a cheap way to skip silence.

## 3. Chunk + stitch, and Whisper's sequential decoding

### 3.1 Overlapping windows (the `transformers` chunked pipeline)

Split into windows of $W$ seconds with overlaps (strides) $s_L, s_R$ on each side, decode all windows
in parallel, and merge. In `transformers`, `pipeline(..., chunk_length_s=W)` uses
`stride_length_s = W / 6` on each side by default. For CTC models the logits of the stride regions are
dropped before decoding, so each frame is decoded from a window that had context on both sides. For
Whisper the windows are merged by timestamps and token overlap; the pipeline warns that chunking is
experimental for seq2seq models. Text-only stitching is also possible: find the longest common
subsequence of words in the overlap and splice there.

### 3.2 Sequential long-form decoding (Whisper)

Whisper predicts timestamp tokens. Decode the first 30 s window; if the last complete segment ends at
time $\tau$, start the next window at $\tau$ (not at 30 s), optionally conditioning on the previous text.
This never cuts a segment in the middle and keeps context, at the price of being sequential. The Whisper
paper describes it together with heuristics that make it reliable on long audio: temperature fallback
when the output is too repetitive (compression-ratio threshold) or too unlikely (log-prob threshold),
and a no-speech probability to skip silent windows (Radford et al., 2022).

#### Code walkthrough: how `HFTranscriber` picks the long-form path

```python
# src/modern_asr/backends/engines.py
def _run(self, audio: np.ndarray, language: str | None) -> Transcript:
    call: dict[str, Any] = {}
    if self.is_whisper:
        gen: dict[str, Any] = {"task": "transcribe"}
        if language:
            gen["language"] = language
        call["generate_kwargs"] = gen
        call["return_timestamps"] = self.options.get("return_timestamps", audio.size > 30 * 16_000)
    out = self.pipe({"raw": audio, "sampling_rate": self.sample_rate}, **call)
    segments = [
        Segment(float(c["timestamp"][0] or 0.0), float(c["timestamp"][1] or 0.0), c["text"])
        for c in out.get("chunks", []) or []
    ]
```

- Audio longer than 30 s automatically gets `return_timestamps=True`. Without `chunk_length_s`, the
  `transformers` ASR pipeline then feeds the *whole* log-mel sequence to Whisper's `generate`, which runs
  the sequential long-form algorithm (§3.2).
- `load_backend("whisper-tiny", chunk_length_s=30)` instead builds the pipeline with chunking (§3.1).
- Timestamps come back as `chunks`, converted to `Segment(start, end, text)`; `None` ends (an
  unfinished last segment) become 0.0, so check `end >= start` before using them.

### 3.3 Comparison

| Strategy | Parallel | Cuts inside words | Keeps context | Typical use |
|---|---|---|---|---|
| Fixed windows | yes | often | no | never in production |
| VAD cut & merge | yes (batch) | rarely | no | batch transcription, WhisperX-style |
| Overlap + stitch | yes (batch) | handled by overlap | partly | CTC/transducer models, fast Whisper |
| Sequential (seek) | no | no | yes | most accurate Whisper recipe |

## 4. Timestamps: where they come from

| Source | Granularity | Notes |
|---|---|---|
| CTC spikes | frame (20-80 ms) | a token's frame is reliable for its *onset*; durations are not modelled (blank fills the rest) |
| TDT durations (Lecture 05) | frame | the model predicts how many frames each token lasts |
| Whisper timestamp tokens | segment, 0.02 s resolution | learned from weakly aligned subtitles; can drift by hundreds of ms |
| Cross-attention + DTW | word, approximate | align decoder tokens to encoder frames via attention weights (`return_timestamps="word"` in transformers) |
| Forced alignment | word / character | needs the transcript; a CTC model + Viterbi (this lecture), MMS aligner, Qwen3-ForcedAligner, Montreal Forced Aligner (HMM-GMM) |

Rule of thumb: use the recognizer's timestamps for navigation, and forced alignment when timing must be
right (subtitles, cutting training data, measuring emission delay as in Lecture 09).

## 5. Forced alignment: Viterbi over the CTC lattice

**Problem.** Given audio $x$ and a known transcript $y = (y_1, \dots, y_U)$, find when each token is
spoken. With a CTC model we have per-frame log-probabilities $\log p_t(c)$, $t = 1..T$.

**Lattice.** Exactly the one used for the CTC loss in Lecture 02: the extended sequence
$l' = (\varnothing, y_1, \varnothing, y_2, \dots, y_U, \varnothing)$ of length $S = 2U+1$; from state $s$
a path can stay at $s$, move to $s+1$, or skip to $s+2$ if $l'_{s+2} \ne \varnothing$ and
$l'_{s+2} \ne l'_s$. The loss *sums* over all paths. Alignment wants the *best* path:

$$
\delta_t(s) = \log p_t(l'_s) + \max\big(\delta_{t-1}(s),\ \delta_{t-1}(s-1),\ \mathbb{1}_\text{skip}(s)\,\delta_{t-1}(s-2)\big),
$$

with $\delta_1(1) = \log p_1(\varnothing)$, $\delta_1(2) = \log p_1(y_1)$, store the argmax as a back-pointer,
end in $\max(\delta_T(S), \delta_T(S-1))$ and backtrace. Cost $O(T \cdot S)$ time and memory. The frames
assigned to the states of $y_u$ give its span; a word's span runs from its first character's first frame
to its last character's last frame.

#### Code walkthrough: from the CTC loss to an aligner

```python
# src/modern_asr/losses/ctc.py
ext = torch.full((L,), blank, dtype=torch.long, device=log_probs.device)
ext[1::2] = target
allow_skip = torch.zeros(L, dtype=torch.bool, device=log_probs.device)
if L > 2:
    allow_skip[2:] = (ext[2:] != blank) & (ext[2:] != ext[:-2])
...
for t in range(1, T):
    stay = alpha
    step = torch.cat([pad1, alpha[:-1]])
    skip = torch.where(allow_skip, torch.cat([pad2, alpha[:-2]]), neg)
    alpha = torch.logsumexp(torch.stack([stay, step, skip]), dim=0) + log_probs[t, ext]
```

- `ext` and `allow_skip` are the lattice; reuse them unchanged.
- Replace `logsumexp` by `max` and keep `argmax` (0 = stay, 1 = from $s-1$, 2 = from $s-2$) per $(t, s)$:
  that is the whole aligner. The notebook's `ctc_forced_align` is this loop in NumPy plus a backtrace.
- The final `logaddexp(alpha[L-1], alpha[L-2])` becomes "end in whichever of the last two states is better".

**Practicalities.**
- **Text normalization first**: the transcript must use the model's alphabet (wav2vec2-base-960h:
  uppercase A-Z, apostrophe, `|` between words). Numbers must be spelled out; unknown characters must be
  mapped or removed.
- **Feasibility**: $T$ must be at least $U$ plus the number of repeated adjacent labels; otherwise there is
  no valid path (the lab raises an error).
- **Wrong or partial transcripts**: add a "star"/garbage token that can absorb unmatched audio, or use
  CTC segmentation (Kürzinger et al., 2020) to find which parts of a long text match the audio. Low
  average log-probability per word flags transcript errors: that is how alignment cleans training data
  (Lecture 12).
- **Long audio**: run the acoustic model on overlapping windows, concatenate frame log-probs, and align
  in one pass with a banded or chunked Viterbi (memory $O(T \cdot S)$ gets large for an hour).
- **Many languages**: MMS (Pratap et al., 2023) released a multilingual CTC aligner that works on
  romanized text, so one model covers many scripts.

## 6. Diarization: who spoke when

```mermaid
flowchart LR
    A[audio] --> B[VAD / segmentation] --> C[speaker embeddings<br/>per window] --> D[clustering] --> E[resegmentation<br/>overlaps] --> F[speaker turns]
    F --> G[assign words by<br/>timestamp overlap]
    H[ASR + word timestamps] --> G --> I[speaker-attributed transcript]
```

- **Modular pipelines** (pyannote; Bredin, 2023): neural segmentation (including overlapped speech) →
  speaker embeddings → clustering → turns. Strong, but every stage has hyper-parameters.
- **End-to-end diarization**: models predict per-frame speaker activities directly; Sortformer
  (Park et al., 2025) orders speakers by arrival time, which makes the output usable as targets for
  speaker-attributed ASR and supports streaming variants.
- **Speaker-attributed ASR**: some 2026 models output speaker labels and timestamps together with text
  (Granite Speech 4.1 Plus, VibeVoice-ASR, per their model cards).
- **Metric**: Diarization Error Rate,
  $\text{DER} = \dfrac{\text{false alarm} + \text{missed speech} + \text{speaker confusion}}{\text{total reference speech}}$,
  usually with a forgiveness collar around boundaries; always say whether overlapped speech was scored.
- **Joining with ASR**: give each word the speaker whose turn overlaps its forced-aligned span most.
  Word timestamps are the glue, which is why alignment and diarization are taught together.

## 7. Lab

Notebook: [`notebooks/10_long_form.ipynb`](../../notebooks/10_long_form.ipynb) (source:
[`notebooks/py/10_long_form.py`](../../notebooks/py/10_long_form.py)). GPU recommended (whisper-small);
on CPU it falls back to whisper-tiny. Downloads: 9 MB of audio (`hf-internal-testing/librispeech_asr_dummy`),
Whisper weights (~150 MB tiny on CPU, ~970 MB small on GPU), `facebook/wav2vec2-base-960h` (~360 MB).

1. **Build a ~4 min clip** from 30+ consecutive LibriSpeech utterances of one speaker (two book chapters)
   with 0.2-0.6 s pauses; keep each sentence's start/end and the full reference.
2. **Strategy A**: fixed 30 s chunks. **B**: energy-VAD cut & merge (≤ 28 s). **C1**: `transformers`
   pipeline with `chunk_length_s=30, batch_size=8`. **C2**: Whisper sequential long-form
   (`backend.transcribe` on the whole clip). Table of WER (with `normalize_en`), wall time and RTFx.
3. Count how many cuts of A and B fall *inside* a sentence; print the text around fixed cuts; plot both
   sets of cuts over the signal envelope.
4. Compare Whisper's segment timestamps with the true sentence starts.
5. **CTC forced alignment from scratch** on one utterance with `facebook/wav2vec2-base-960h`: Viterbi,
   backtrace, word spans and a per-word confidence; plot words on the log-mel spectrogram and the
   Viterbi path over the emission matrix; compare with greedy CTC word times.

Expected: A has the most boundary damage (its cuts fall inside sentences, B's fall in pauses); B and C2
are close; C1's batching pays off on a GPU but not on a CPU; forced-aligned word starts agree with greedy
CTC starts where greedy decoding is correct. Exact WERs and timings vary with model and hardware. One CPU
run with whisper-tiny (laptop, 2026-12-18; 246 s clip, 40 sentences, 568 words):

| Strategy | WER | Wall time |
|---|---|---|
| A. fixed 30 s chunks (8/8 cuts inside sentences) | 24.8% | 7.8 s |
| B. VAD cut & merge ≤ 28 s | 10.9% | 9.6 s |
| C1. pipeline `chunk_length_s=30`, `batch_size=8` | 12.5% | 43.1 s |
| C2. Whisper sequential long-form | 12.2% | 11.5 s |

In the same run, the forced alignment of a 4.75 s utterance (15 words) gave word starts identical to the
greedy CTC word starts, since greedy decoding was error-free on it.

CLI equivalents:

```bash
masr transcribe lecture.mp3 -m whisper-large-v3-turbo -l en --json   # > 30 s: sequential long-form, segments in JSON
masr bench -m whisper-tiny -d earnings22 --limit 20                   # longer, harder English utterances
```

## 8. Common pitfalls
- **Joining fixed chunks.** Words at boundaries are cut, duplicated or lost. Detect it by aligning the
  hypothesis to the reference and looking at error positions near multiples of 30 s.
- **Hallucinations in silence and music.** Long recordings have minutes of non-speech; Whisper may
  repeat or invent text there. Use a VAD, the no-speech threshold, and check the compression ratio of
  each segment's text (very repetitive text compresses unusually well).
- **Trusting segment timestamps as word timestamps.** Whisper's segment boundaries can be off by
  hundreds of ms and segments do not follow sentences. Use forced alignment when timing matters.
- **Aligning an unnormalized transcript.** Digits, punctuation or lowercase letters outside the CTC
  vocabulary break alignment or silently drop characters. Assert the vocabulary covers the text.
- **Mismatched sample rates / frame rates.** wav2vec2 outputs one frame per 320 samples at 16 kHz (20 ms);
  compute the frame duration from `audio_len / num_frames`, not from a constant you assumed.
- **Measuring long-form WER on concatenated short utterances only.** Our clip has clean, read speech
  and artificial pauses; real long-form audio has overlaps, music and disfluencies. Use it to compare
  strategies, not to promise a production number.
- **Diarization metrics without the protocol.** DER changes a lot with the collar and with whether
  overlapped speech is scored; report both settings.

## 9. Exercises
1. ★ Change the overlap of the chunked pipeline (`stride_length_s` = 0, 1, 2, 5 s) and plot WER and wall
   time.
   <details><summary>Hint</summary>Pass <code>stride_length_s=…</code> next to
   <code>chunk_length_s</code> in the pipeline call; 0 means no overlap.</details>
2. ★ Sweep the VAD parameters of strategy B (`min_gap_s`, `max_s`, `threshold_db`) and report how many
   cuts fall inside sentences.
   <details><summary>Hint</summary>Reuse <code>inside_speech()</code> from the notebook.</details>
3. ★★ Measure word timestamp error of Whisper word timestamps (`return_timestamps="word"`) against the
   forced alignment on 20 utterances. Report median and p90 of |start error|.
   <details><summary>Hint</summary>Normalize both word lists with <code>normalize_en</code> and match
   words with the alignment path from Lecture 11's <code>align_path</code>.</details>
4. ★★ Implement text stitching for overlapping windows: transcribe windows of 30 s with 5 s overlap and
   merge consecutive texts at the longest common word subsequence of the overlap.
   <details><summary>Hint</summary>Only search the last ~15 words of window i and the first ~15 of
   window i+1.</details>
5. ★★★ Align the whole 4-minute clip: compute wav2vec2 log-probs on 20 s windows with 2 s overlap,
   keep only the central frames of each window, concatenate, and run one Viterbi over the full
   reference. Check sentence starts against the ground truth.
   <details><summary>Hint</summary>Memory is T × S back-pointers: store them as int8 and the scores
   for two time steps only.</details>
6. ★★ Add a "garbage" state to `ctc_forced_align` that can absorb audio not in the transcript, and test
   it by deleting one sentence from the reference.
   <details><summary>Hint</summary>Use the blank's log-prob (or a constant penalty) as the garbage
   emission score.</details>

## 10. Check your understanding
1. Why does VAD cut & merge beat fixed 30 s windows even with the same model?
2. What does Whisper's sequential long-form algorithm do after decoding a window, and what does it cost?
3. In forced alignment, what changes compared with the CTC loss computation?
4. Why are word *end* times from CTC less reliable than start times?
5. What three error types make up DER, and why is a collar used?

<details><summary>Answers</summary>

1. Its cuts fall in pauses, so no word is split and each segment is complete speech; fixed windows cut
   through words and lose context at every boundary.
2. It moves the next window's start to the last predicted segment timestamp (so no segment is cut) and can
   condition on previous text; it is sequential, so windows cannot be batched for one file.
3. The sum over paths (`logsumexp`) becomes a max with back-pointers; the lattice and transitions are identical.
4. CTC emits a token on one or a few "spike" frames and blanks elsewhere; the blank frames after a word
   could belong to the word or the pause, so the end is ambiguous.
5. False alarm (non-speech labelled as a speaker), missed speech, and speaker confusion; the collar ignores a
   small window around reference boundaries because human boundary annotations are themselves uncertain.
</details>

## 11. Further reading
- ⭐ Bain, M., Huh, J., Han, T., Zisserman, A. (2023). *WhisperX: Time-Accurate Speech Transcription of Long-Form Audio*. Interspeech 2023. https://arxiv.org/abs/2303.00747
- ⭐ Radford, A., Kim, J. W., Xu, T., Brockman, G., et al. (2022). *Robust Speech Recognition via Large-Scale Weak Supervision*. ICML 2023. https://arxiv.org/abs/2212.04356
- Graves, A., Fernández, S., Gomez, F., Schmidhuber, J. (2006). *Connectionist Temporal Classification: Labelling Unsegmented Sequence Data with Recurrent Neural Networks*. ICML 2006. https://doi.org/10.1145/1143844.1143891
- Kürzinger, L., Winkelbauer, D., Li, L., Watzel, T., et al. (2020). *CTC-Segmentation of Large Corpora for German End-to-end Speech Recognition*. SPECOM 2020. https://arxiv.org/abs/2007.09127
- Pratap, V., Tjandra, A., Shi, B., Tomasello, P., et al. (2023). *Scaling Speech Technology to 1,000+ Languages*. arXiv. https://arxiv.org/abs/2305.13516
- McAuliffe, M., Socolof, M., Mihuc, S., Wagner, M., Sonderegger, M. (2017). *Montreal Forced Aligner: Trainable Text-Speech Alignment Using Kaldi*. Interspeech 2017. https://doi.org/10.21437/Interspeech.2017-1386
- Bredin, H. (2023). *pyannote.audio 2.1 speaker diarization pipeline: principle, benchmark, and recipe*. Interspeech 2023. https://doi.org/10.21437/Interspeech.2023-105
- Park, T. J., Kanda, N., Dimitriadis, D., Han, K. J., et al. (2022). *A Review of Speaker Diarization: Recent Advances with Deep Learning*. Computer Speech & Language 72. https://arxiv.org/abs/2101.09624
- Park, T., Medennikov, I., Dhawan, K., Wang, W., et al. (2025). *Sortformer: A Novel Approach for Permutation-Resolved Speaker Supervision in Speech-to-Text Systems*. ICML 2025. https://arxiv.org/abs/2409.06656
- Shi, X., Wang, X., Guo, Z., Wang, Y., et al. (2026). *Qwen3-ASR Technical Report* (includes Qwen3-ForcedAligner). arXiv. https://arxiv.org/abs/2601.21337
- `transformers` ASR pipeline (chunking, timestamps): https://huggingface.co/docs/transformers/main_classes/pipelines

## Vietnamese corner
- **Alignment needs a Vietnamese acoustic model.** An English character CTC model cannot align
  Vietnamese text. Options: a Vietnamese wav2vec2/w2v-BERT CTC fine-tune (Lecture 07), or a multilingual
  aligner (MMS uses romanized text; diacritics are lost in romanization, so map times back to the original
  syllables by position).
- **Syllables are the natural unit.** Vietnamese words are written as space-separated syllables, so
  "word" timestamps are syllable timestamps; subtitles usually group them into phrases.
- **Normalize before aligning.** NFC, one tone-placement convention (`normalize_vi`), and numbers
  spelled out the way they are spoken ("15/3" → "mười lăm tháng ba"), otherwise the transcript does not
  match the audio.
- **Podcasts and lectures** are the typical long-form Vietnamese use case and often mix in English terms;
  check that segment boundaries do not fall inside code-switched phrases.
- **Data building**: forced alignment + confidence filtering is the standard way to turn long Vietnamese
  recordings with approximate transcripts into training utterances (Lecture 12).

← [Lecture 09](../09_streaming/README.md) · [Course index](../README.md) · [Lecture 11](../11_evaluation/README.md) →
