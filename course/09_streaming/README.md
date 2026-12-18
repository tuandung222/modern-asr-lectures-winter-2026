# Lecture 09 · Streaming ASR

> **Level** intermediate · **Time** ~3 h (reading + lab) ·
> **Prerequisites** Lecture 03, 04, 05 · **Runtime** CPU (GPU optional) · _Last updated: 2026-12-18 23:16 (GMT+7)_

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/09_streaming.ipynb)

**Code:** [`streaming/`](../../src/modern_asr/streaming/) (`local_agreement.py`, `vad.py`, `session.py`) ·
[`models/conformer.py`](../../src/modern_asr/models/conformer.py) (`chunk_attention_mask`) ·
**Tests:** `tests/test_streaming.py`, `tests/test_models.py`

## Learning objectives
- **Define** first-partial latency, finalization latency, emission delay and RTF, and measure each one on a stream.
- **Explain** the three ways to build a streaming recognizer (re-decoding with LocalAgreement, chunked/cache-aware encoders, natively streaming decoders) and what each costs.
- **Trace** a 100 ms audio chunk through `StreamingSession`: VAD, endpointing, re-decoding, commit.
- **Derive** the commit delay of LocalAgreement-n and the compute cost of re-decoding vs. a cache-aware encoder.
- **Tune** `step_s`, `agreement_n` and `endpoint_silence_s` against latency, flicker, WER and compute.
- **Distinguish** VAD, endpointing and turn detection, and say when an energy VAD stops being enough.

## 1. Motivation

Everything so far was *offline*: the model sees the whole recording, then answers. Captions, dictation
and voice agents cannot wait. They need text while the person is still talking, and they need to know
when the person has stopped. Two numbers decide whether a streaming system feels good: how soon words
appear, and how often words already on screen change. A third decides whether it can be deployed at
all: compute per second of audio, multiplied by the number of concurrent streams.

Lecture 04 left us with Whisper, an attention encoder-decoder that needs a full 30 s window. Lecture 05
introduced transducers, which emit as frames arrive. This lecture connects the two worlds: we first turn
*any* offline model into a streaming one (the cheap trick, implemented in `src/modern_asr/streaming/`),
then look at what models designed for streaming do differently, and how to measure the difference.

## 2. Latency, precisely

```mermaid
flowchart LR
    A[speech starts] -->|first-partial latency| B[first partial on screen]
    C[word w ends in the audio] -->|emission delay of w| D[w shown / committed]
    E[speech ends] -->|endpoint silence| F[endpoint fires] -->|final decode| G[final text on screen]
```
Finalization latency is the whole E → G path.

Let $s_k$ and $e_k$ be the start and end of speech in utterance $k$, and let events carry the wall-clock
time $t$ at which the user sees them.

| Metric | Definition | Dominated by |
|---|---|---|
| First-partial latency | $t(\text{first event after } s_k) - s_k$ | decode cadence (`step_s`), decode time |
| Finalization latency | $t(\text{final}_k) - e_k$ | endpoint silence + last decode |
| Emission delay of word $w$ | $t(w \text{ shown or committed}) - \text{end}(w)$ | chunk size / agreement / look-ahead |
| RTF (real-time factor) | $\dfrac{\text{compute seconds}}{\text{audio seconds}}$ | model size, step rate, concurrency |

Two kinds of latency add up:
- **Algorithmic latency**: how much future audio the method *must* wait for (a chunk, a look-ahead, an
  endpoint timeout, $n$ agreeing hypotheses). It exists even on infinitely fast hardware.
- **Computational latency**: how long the computation takes once the audio is there.

For a stream to keep up, $\text{RTF} < 1$ must hold *under load*: if a server handles $C$ concurrent
streams on one GPU, each stream gets roughly $1/C$ of it. If RTF is above 1 for long, the queue
grows without bound and latency diverges. Report latency as **percentiles** (p50, p90, p99), not means:
users remember the slow moments.

## 3. Three ways to stream

| | Re-decode + LocalAgreement | Chunked / cache-aware encoder | Natively streaming decoder |
|---|---|---|---|
| Works with | any offline model (Whisper, speech-LLMs) | models trained with chunk masks | transducers, delayed-streams models |
| Compute per step | whole buffer (Whisper: a 30 s window) | only the new chunk | only the new frames |
| Latency knob | `step_s`, `agreement_n` | chunk size, look-ahead | chunk size, emission regularization |
| Output stability | unstable tail, committed prefix | monotonic (CTC / transducer) | monotonic |
| In this repo | `StreamingSession` | `chunk_attention_mask` (training-time simulation) | discussed only |

### 3.1 Re-decode + LocalAgreement

Keep a growing buffer of the current utterance. Every `step_s` seconds, re-transcribe the *whole*
buffer. A full-buffer hypothesis changes as more context arrives, so we only **commit** (show as
stable, never retract) the longest prefix that the last $n$ hypotheses agree on. This is
LocalAgreement-$n$ from Whisper-Streaming (Macháček et al., 2023).

**Commit delay.** Suppose a word ends at time $\tau$ and the model needs $\delta$ seconds of right
context before it transcribes it reliably. The first decode that contains it happens at the next decode
tick after $\tau + \delta$ (on average half a step later); $n-1$ more agreeing decodes follow, each one
step apart, and each decode takes $t_\text{dec}$:

$$
\mathbb{E}[\text{commit delay}] \approx \delta + \tfrac{1}{2}\,\text{step} + (n-1)\,\text{step} + t_\text{dec}.
$$

**Compute.** One decode per step, each over the whole buffer. For Whisper the encoder always processes
a padded 30 s window, so encoder work per second of audio is about $30/\text{step}$ seconds of audio,
and

$$
\text{RTF} \approx \frac{t_\text{dec}}{\text{step}} .
$$

Halving the step halves the delay term and doubles the compute. The `max_utterance_s` cap (25 s by
default) keeps the buffer inside Whisper's window.

#### Code walkthrough: `LocalAgreement`

```python
# src/modern_asr/streaming/local_agreement.py
def update(self, hypothesis: list[str]) -> list[str]:
    """Feed the newest full-buffer hypothesis (as words). Returns the newly committed words."""
    self.history.append(hypothesis)
    if len(self.history) < self.n:
        return []
    agreed = common_prefix(list(self.history))
    k = len(self.committed)
    if len(agreed) > k and agreed[:k] == self.committed:
        new = agreed[k:]
        self.committed = agreed
        return new
    return []


def partial(self) -> list[str]:
    """Uncommitted tail of the newest hypothesis."""
    if not self.history:
        return []
    latest = self.history[-1]
    k = len(self.committed)
    return latest[k:] if latest[:k] == self.committed else latest
```

- `history` is a `deque(maxlen=n)`: only the last $n$ hypotheses vote.
- Words are committed only if the agreed prefix *extends* what is already committed. If the newest
  hypotheses contradict a committed word, nothing new is committed until they agree again: committed
  text is never retracted inside an utterance.
- With $n=1$ every hypothesis is committed immediately: lowest delay, but committed words can later be
  contradicted by the final decode (you will measure this "broken commit" rate in the lab).
- Agreement is exact string equality on words, so `"Quilter"` and `"Quilter,"` disagree (Exercise 4).

### 3.2 Chunked and cache-aware encoders

Train the encoder so that frame $i$ can only see its own chunk and some past chunks. With chunk size
$C$ frames, chunk index $c(i) = \lfloor i/C \rfloor$ and $L$ left chunks, frame $i$ may attend to frame $j$ iff

$$
c(i) - L \;\le\; c(j) \;\le\; c(i) \qquad (L = \infty \text{ for unlimited history}).
$$

Every convolution must also be **causal** (pad only on the left), otherwise each layer leaks
$(K-1)/2$ future frames and the look-ahead grows with depth. With both constraints, outputs for a
completed chunk never change when more audio arrives. At inference you therefore keep a **cache**:
per layer, the keys/values of the last $L$ chunks and the last $K-1$ inputs of each convolution, and
process only the new chunk. Compute per second of audio is constant ($O(\text{new audio})$, not
$O(\text{buffer})$), and the algorithmic latency is the chunk duration plus any look-ahead: with 4×
subsampling (40 ms frames) a chunk of $C=8$ frames is 320 ms.

#### Code walkthrough: `chunk_attention_mask`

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

and in `ConvModule` the depthwise convolution switches to left-only padding when the model is streaming:

```python
# src/modern_asr/models/conformer.py
self.pad = (kernel - 1, 0) if causal else ((kernel - 1) // 2, (kernel - 1) // 2)
```

- The mask returns `True` for *blocked* positions, the convention of `nn.MultiheadAttention`'s boolean
  `attn_mask`.
- `ConformerCTC(chunk_size=…)` sets `causal = chunk_size is not None`, so mask and causal convolution
  always come together.
- The repo model has **no cache**: it simulates streaming at training time (the trick behind
  cache-aware models). The lab verifies numerically that past outputs do not change when future audio
  is appended; Exercise 3 asks you to implement the cache.
- Production examples: NeMo's cache-aware FastConformer (Noroozi et al., 2024), Nemotron 3.5 ASR
  (latency selectable between 80 ms and 1.12 s at inference, per its release coverage), streaming
  Zipformer models in sherpa-onnx (Lecture 15). Emformer (Shi et al., 2021) and WeNet's U2
  (Yao et al., 2021) are earlier designs of the same idea.

### 3.3 Natively streaming decoders

- **Transducers (RNN-T, TDT)** decide at every encoder frame whether to emit a token or advance
  (Lecture 05). With a chunked encoder they emit as audio arrives and never retract. Their weak spot is
  *emission delay*: training can learn to wait for more context before emitting; FastEmit
  (Yu et al., 2021) regularizes this. He et al. (2019) describe an on-device streaming RNN-T.
- **Delayed-streams models** (Kyutai STT; Zeghidour et al., 2025) treat text as a second stream,
  time-shifted relative to the audio by a fixed delay, and decode both with one decoder-only model:
  latency is that delay, by construction.
- **Streaming speech-LLMs**: Voxtral Mini 4B Realtime, Qwen3-ASR (streaming and offline inference in
  one model per its technical report) and VibeVoice-ASR-Streaming (per release coverage) bring
  LLM-style decoders to streaming. Check each model card for the latency it supports.

```mermaid
flowchart LR
    mic[100 ms chunks] --> vad[VAD + endpointer]
    vad -->|speech| buf[utterance buffer]
    buf -->|every step_s| dec[offline model<br/>re-decode buffer]
    dec --> la[LocalAgreement-n]
    la -->|partial: committed + tail| ui[screen]
    vad -->|endpoint| fin[final decode] -->|final| ui
    mic -.-> enc[cache-aware encoder<br/>new chunk only] -.-> td[CTC / transducer] -.->|monotonic tokens| ui
```

## 4. VAD, endpointing and turn detection

Three different decisions, often confused:

| Decision | Question | Granularity | Typical tool |
|---|---|---|---|
| VAD | is this frame speech? | 10-30 ms frames | energy threshold, Silero VAD, TEN VAD, MarbleNet |
| Endpointing | is this utterance over? | after each frame | VAD + trailing-silence timeout + max length |
| Turn detection | has the user finished their turn? | after each pause | text/prosody model (voice agents) |

A pause is not the end of a turn: people pause mid-sentence to think ("I'd like to book... a table for
two"). Voice agents that endpoint on silence alone interrupt users; they add a **turn detector** that
looks at the words and prosody so far (see Voice Activity Projection, Ekstedt & Skantze, 2022) and
shorten or extend the timeout accordingly.

#### Code walkthrough: `EnergyVAD` and `Endpointer`

```python
# src/modern_asr/streaming/vad.py
def speech_frames(self, audio: np.ndarray) -> np.ndarray:
    n = audio.size // self.frame_len
    if n == 0:
        return np.zeros(0, dtype=bool)
    frames = audio[: n * self.frame_len].reshape(n, self.frame_len)
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
    return 20.0 * np.log10(np.maximum(rms, 1e-10)) > self.threshold_db


# class Endpointer
def push(self, chunk: np.ndarray) -> bool:
    audio = np.concatenate([self._rest, chunk])
    flags = self.vad.speech_frames(audio)
    self._rest = audio[flags.size * self.vad.frame_len :]
    frame_s = self.vad.frame_ms / 1000
    for is_speech in flags:
        if is_speech:
            self.had_speech = True
            self.trailing_silence_s = 0.0
        else:
            self.trailing_silence_s += frame_s
    return self.endpoint
```

- A frame is speech if its RMS level exceeds `threshold_db` dBFS (-40 by default). This works when the
  noise floor is far below speech; it fails with music, babble or a loud fan.
- `_rest` carries the samples that did not fill a whole 30 ms frame into the next call, so chunk size does
  not change the decisions.
- `endpoint` is `had_speech and trailing_silence_s >= min_silence_s`: no endpoint before any speech.

## 5. Putting it together: `StreamingSession`

```mermaid
sequenceDiagram
    participant C as client (100 ms chunks)
    participant S as StreamingSession
    participant M as backend.transcribe
    C->>S: push(chunk)
    S->>S: buffer += chunk, endpointer.push(chunk)
    alt no speech yet
        S->>S: keep 0.3 s pre-roll, no compute
    else endpoint or buffer >= max_utterance_s
        S->>M: decode whole buffer
        M-->>S: words
        S-->>C: final, reset buffer/agreement/endpointer
    else step_s of new audio since last decode
        S->>M: decode whole buffer
        M-->>S: words
        S->>S: LocalAgreement.update(words)
        S-->>C: partial (committed + unstable)
    end
```

#### Code walkthrough: `StreamingSession.push`

```python
# src/modern_asr/streaming/session.py
def push(self, chunk: np.ndarray) -> list[StreamEvent]:
    chunk = np.asarray(chunk, dtype=np.float32)
    self.buffer = np.concatenate([self.buffer, chunk])
    self.since_decode += chunk.size
    self.total_samples += chunk.size
    endpoint = self.endpointer.push(chunk)

    if not self.endpointer.had_speech:  # only silence so far: keep a short pre-roll, no compute
        keep = int(0.3 * self.sr)
        self.buffer = self.buffer[-keep:]
        self.since_decode = 0
        return []
    if endpoint or self.buffer.size >= self.config.max_utterance_s * self.sr:
        return self._final()
    if self.since_decode >= self.config.step_s * self.sr:
        self.agreement.update(self._decode())
        committed = " ".join(self.agreement.committed)
        unstable = " ".join(self.agreement.partial())
        text = f"{committed} {unstable}".strip()
        return [StreamEvent("partial", text, committed, unstable, self.utterance, self.now_s)]
    return []
```

- **No speech, no compute**: while only silence has arrived, the buffer is trimmed to a 0.3 s pre-roll so
  the first phoneme is not clipped.
- **Final = one more full decode** of the utterance (in `_final`, unless the last decode is already
  up to date). That is why the final WER of this design is close to the offline model's WER.
- `StreamEvent.audio_end_s` is the *stream* time at which the event was produced. Wall-clock lag is
  `wall_time - audio_end_s` (the `masr stream-file` client prints it).
- The session is backend-agnostic: it only calls `backend.transcribe(buffer, language=...)`. The same
  class powers the WebSocket endpoint of `masr serve` (Lecture 14).

## 6. Lab

Notebook: [`notebooks/09_streaming.ipynb`](../../notebooks/09_streaming.ipynb) (source:
[`notebooks/py/09_streaming.py`](../../notebooks/py/09_streaming.py)). CPU is enough: whisper-tiny on CPU,
whisper-base when a GPU is present. Downloads: the 9 MB `hf-internal-testing/librispeech_asr_dummy`
parquet file and the Whisper weights (~150 MB tiny, ~290 MB base).

1. **Build a stream**: ~20 s of consecutive LibriSpeech utterances joined by 1.5 s pauses at -65 dBFS.
   Ground-truth speech start/end per utterance comes from construction.
2. **Inside the VAD**: plot frame levels, the threshold, the endpointer's trailing-silence counter and
   where endpoints fire; sweep `threshold_db` from -60 to -20 dB and count detected utterances.
3. **Stream it** in 100 ms chunks through `StreamingSession(load_backend(...))` with a *virtual wall
   clock*: audio arrives in real time, each decode advances the clock by its measured compute time.
   Print the event log, plot the timeline, compute first-partial and finalization latency.
4. **Sweep** `step_s ∈ {0.5, 1, 2}` × `agreement_n ∈ {1, 2, 3}`: commit lag, flicker (display
   rewrites and broken commits), WER of the finals, decodes and RTF.
5. **Cache-aware encoders**: visualize `chunk_attention_mask`; check that a chunked `ConformerCTC` gives
   identical outputs for completed chunks with and without future audio (a full-context model does
   not); plot cumulative encoder work for re-decoding vs. a cache-aware encoder.

Expected behaviour (exact numbers vary by hardware and model): finalization latency ≈ 0.6 s endpoint
silence + one chunk + one decode; commit lag grows with `step_s` and `agreement_n`; a longer agreement
horizon breaks fewer commits (noisy on a short stream); WER barely changes across the grid; RTF roughly
doubles when `step_s` halves. For reference, one run of the notebook on a laptop CPU with whisper-tiny
(2026-12-18): 28.5 s stream, 3 utterances (the endpointer split the longest one at a pause, giving 4);
first-partial latency ≈ 1.2 s and finalization latency ≈ 1.1 s at `step_s = 1`; commit lag 1.2 s
(`step_s = 1`, `n = 2`) up to 4.2 s (`step_s = 2`, `n = 3`); WER of the finals 6.8% in every
configuration; RTF 0.18-0.57. The chunked `ConformerCTC` reproduced past outputs to within 1.5e-6, the
full-context one changed them by up to 0.8.

CLI equivalents (a real WebSocket round trip, real time):

```bash
masr serve -m whisper-tiny &                  # REST + WebSocket /v1/stream
masr stream-file talk.wav -l en               # prints partials (dim) and finals with their lag
masr stream-file talk.wav --no-realtime       # as fast as possible: shows compute-bound lag
masr toy-train --chunk 4                      # chunked-attention Conformer on toy data vs full context
```

## 7. Common pitfalls
- **Measuring latency offline without a clock.** Feeding chunks as fast as possible hides queueing.
  Simulate arrival times (as in the lab) or stream in real time, and report p50/p90.
- **Forgetting that Whisper pads to 30 s.** Re-decoding a 2 s buffer costs a full 30 s encoder pass:
  RTF is set by `step_s`, not by the buffer length. Detect it by timing decodes of different lengths.
- **Endpoint timeout too short.** Finals arrive faster but sentences get cut at natural pauses: the
  number of finals exceeds the number of utterances. Plot finals against ground-truth ends.
- **Energy VAD in noise.** The frame-level histogram stops being bimodal; the endpointer never fires or
  fires constantly. Switch to a neural VAD; test with the noise your users have.
- **Comparing raw strings in LocalAgreement.** Case and punctuation changes ("now" vs "now,") block
  commits. Normalize words before agreement but display the original text.
- **Rendering `partial` text blindly.** If the newest hypothesis contradicts committed words,
  `LocalAgreement.partial()` returns the whole newest hypothesis, so `committed + unstable` repeats words.
  Decide how your UI shows a contradiction (Exercise 5).
- **Features computed on a prefix.** `torch.stft(center=True)` reflect-pads the signal end, so features of
  the last frames change when audio is appended. Streaming front-ends compute features incrementally.
- **RTF measured with one stream.** A server with $C$ streams needs $C \times \text{RTF} < 1$ per device,
  with headroom for bursts.

## 8. Exercises
1. ★ Plot finalization latency vs `endpoint_silence_s ∈ {0.2, 0.4, 0.6, 1.0}` on the lab stream. Where do
   utterances start being split?
   <details><summary>Hint</summary>Count finals per ground-truth utterance; LibriSpeech has
   within-sentence pauses of a few hundred ms.</details>
2. ★ Replay the lab stream in real time (sleep 100 ms per chunk) and compare measured lag with the
   virtual-clock estimate.
   <details><summary>Hint</summary>Use <code>time.perf_counter()</code> around <code>push</code> and
   compare <code>wall - audio_end_s</code>; on CPU, decode time dominates.</details>
3. ★★★ Implement a real cache for `ConformerCTC`: per layer, keep keys/values of the last `left_chunks`
   chunks and the last `kernel - 1` inputs of the depthwise convolution; process one chunk at a time and
   verify the outputs equal full-sequence outputs under the chunk mask.
   <details><summary>Hint</summary>Positions are absolute sinusoids: pass the chunk's frame offset. The
   4× subsampling convolutions also need a small input cache (6 input frames) to be exact.</details>
4. ★★ Make LocalAgreement compare `normalize_en(word)` instead of raw words. Measure commit lag and
   broken commits before and after.
   <details><summary>Hint</summary>Keep two lists: normalized words for agreement, original words for
   display; commit by index.</details>
5. ★★ When the newest hypothesis contradicts committed words, what should `StreamEvent.text` be? Write a
   failing test, then fix it in a subclass of `StreamingSession`.
   <details><summary>Hint</summary>One option: committed words + the newest hypothesis after their
   longest common prefix.</details>
6. ★★ Set `LANG = "vi"` in the notebook and run it on FLEURS-vi with whisper-base or larger on a GPU. Which
   metric changes most compared with English?
   <details><summary>Hint</summary>Look at broken commits: diacritics flip between decodes.</details>

## 9. Check your understanding
1. Why does the final WER of re-decode + LocalAgreement stay close to the offline WER?
2. With `step_s = 1` and `agreement_n = 3`, roughly how long after a word is spoken is it committed?
3. Why must convolutions be causal in a chunked encoder, even though attention is already masked?
4. What is the difference between endpointing and turn detection?
5. Your server handles 40 streams per GPU and one decode of the model takes 80 ms. What is the smallest
   `step_s` that keeps up?

<details><summary>Answers</summary>

1. Because the final is a fresh decode of the whole utterance by the same offline model; streaming only
   changes *when* intermediate text appears, not the final input.
2. About $\delta + 0.5 + 2 \times 1 + t_\text{dec}$ seconds, i.e. ≳ 2.5 s plus decode time and right-context need.
3. Each non-causal convolution looks $(K-1)/2$ frames into the future; stacked over layers the look-ahead
   grows and outputs of a "completed" chunk would still change when new audio arrives.
4. Endpointing decides that the audio of an utterance has ended (silence timeout); turn detection decides
   that the speaker has finished what they wanted to say, using words and prosody, and can override a pause.
5. Each stream needs one 80 ms decode per step; 40 streams need 3.2 s of compute per step, so
   `step_s` must be above 3.2 s (in practice larger, for headroom), or the model must get faster / batch.
</details>

## 10. Further reading
- ⭐ Macháček, D., Dabre, R., Bojar, O. (2023). *Turning Whisper into Real-Time Transcription System*. IJCNLP-AACL 2023 (system demonstrations). https://arxiv.org/abs/2307.14743
- ⭐ Noroozi, V., Majumdar, S., Kumar, A., Balam, J., et al. (2024). *Stateful Conformer with Cache-based Inference for Streaming Automatic Speech Recognition*. ICASSP 2024. https://arxiv.org/abs/2312.17279
- Shi, Y., Wang, Y., Wu, C., Yeh, C.-F., et al. (2021). *Emformer: Efficient Memory Transformer Based Acoustic Model for Low Latency Streaming Speech Recognition*. ICASSP 2021. https://arxiv.org/abs/2010.10759
- Yao, Z., Wu, D., Wang, X., Zhang, B., et al. (2021). *WeNet: Production Oriented Streaming and Non-streaming End-to-End Speech Recognition Toolkit*. Interspeech 2021. https://arxiv.org/abs/2102.01547
- He, Y., Sainath, T. N., Prabhavalkar, R., McGraw, I., et al. (2019). *Streaming End-to-end Speech Recognition for Mobile Devices*. ICASSP 2019. https://arxiv.org/abs/1811.06621
- Yu, J., Chiu, C.-C., Li, B., Chang, S., et al. (2021). *FastEmit: Low-latency Streaming ASR with Sequence-level Emission Regularization*. ICASSP 2021. https://arxiv.org/abs/2010.11148
- Zeghidour, N., Kharitonov, E., Orsini, M., Volhejn, V., et al. (2025). *Streaming Sequence-to-Sequence Learning with Delayed Streams Modeling*. arXiv. https://arxiv.org/abs/2509.08753
- Ekstedt, E., Skantze, G. (2022). *Voice Activity Projection: Self-supervised Learning of Turn-taking Events*. Interspeech 2022. https://arxiv.org/abs/2205.09812
- Shi, X., Wang, X., Guo, Z., Wang, Y., et al. (2026). *Qwen3-ASR Technical Report*. arXiv. https://arxiv.org/abs/2601.21337
- Silero VAD: https://github.com/snakers4/silero-vad · TEN VAD: https://github.com/TEN-framework/ten-vad
- Model landscape with sources for the 2026 streaming models: [docs/landscape-2026.md](../../docs/landscape-2026.md)

## Vietnamese corner
- **Agreement is harder.** Diacritics carry tone, and a model can flip "má" ↔ "mà" between two decodes
  of the same audio. Exact-match agreement then delays commits; agree on `normalize_vi` forms (NFC, one
  tone-placement convention) and keep diacritics: never strip them to "help" agreement.
- **Syllables are short words.** Vietnamese WER counts syllables, so a commit lag measured in words
  corresponds to less audio than in English; compare latency in seconds, not in words.
- **Endpointing and tones.** Utterance-final falling tones and creaky voice drop in energy; an energy
  VAD with a high threshold can clip the last syllable. Check the last word of finals.
- **Models.** Whisper-tiny/base are weak on Vietnamese (this repo measured 72% WER for whisper-tiny on 20
  FLEURS-vi utterances, CPU). For a real VI streaming demo use PhoWhisper or Whisper large-v3-turbo with
  re-decoding, or a Vietnamese Zipformer transducer in sherpa-onnx for native streaming (Lecture 15).

← [Lecture 08](../08_speech_llm/README.md) · [Course index](../README.md) · [Lecture 10](../10_long_form/README.md) →
