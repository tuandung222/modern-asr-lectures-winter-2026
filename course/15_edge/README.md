# Lecture 15 · Edge & on-device ASR

> **Level** intermediate · **Time** ~3 h (reading + lab) ·
> **Prerequisites** Lecture 02, 03, 05, 09, 13 · **Runtime** CPU · _Last updated: 2026-12-18 23:00 (GMT+7)_

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/15_edge.ipynb)

**Code:** [`backends/engines.py`](../../src/modern_asr/backends/engines.py) (`SherpaTranscriber`) ·
[`configs/models.yaml`](../../src/modern_asr/configs/models.yaml) (`zipformer-vi-sherpa`, `moonshine-base`) ·
[`models/conformer.py`](../../src/modern_asr/models/conformer.py) (export target) ·
**Notebook source:** [`notebooks/py/15_edge.py`](../../notebooks/py/15_edge.py)

## Learning objectives
- **Budget** an on-device recognizer: memory for weights and activations, compute per second of audio, latency and energy.
- **Choose** between the 2026 edge runtimes (sherpa-onnx, whisper.cpp, MLX / Core ML, Jetson + TensorRT) for a given device and language.
- **Run** a pre-trained int8 Zipformer transducer through sherpa-onnx with the repo's `SherpaTranscriber`, and measure WER and RTFx at different thread counts.
- **Export** a PyTorch model to ONNX with a dynamic time axis, verify numerical parity, and apply dynamic int8 quantization.
- **Explain** why transducer and CTC models dominate on-device ASR, and where small encoder-decoders such as Moonshine fit.

## 1. Motivation

Lectures 13 and 14 made recognition cheap on a server: quantize, batch, keep the GPU busy. Many
products cannot send audio to a server at all. A dictation keyboard must work in a tunnel; a hearing
aid or a car cannot tolerate a network round trip; a hospital may not be allowed to let audio leave
the building; a voice command ("next slide", "bật đèn") must react in a few hundred milliseconds on a
battery. In all of these the model runs **on the device that holds the microphone**.

That changes the objective. On a server we maximize throughput (RTFx at large batch size) subject to an
accuracy target. On a device we have **batch size 1**, a fixed memory ceiling, a thermal and battery
budget, and a user waiting for each word. The questions become: does it fit, does it keep up with real
time on one or two cores, and how much accuracy did we give away to get there?

## 2. The device budget

### 2.1 Memory
Weights dominate. A model with $P$ parameters stored at $b$ bits needs

$$
M_\text{weights} \approx \frac{P \cdot b}{8}\ \text{bytes}.
$$

| Parameters | fp32 | fp16 / bf16 | int8 | 4-bit |
|---|---|---|---|---|
| 30 M (small Zipformer, Moonshine tiny ≈ 27 M) | 120 MB | 60 MB | 30 MB | 15 MB |
| 100 M (wav2vec2-base, Moonshine base ≈ 61 M) | 400 MB | 200 MB | 100 MB | 50 MB |
| 600 M (Parakeet / Nemotron class) | 2.4 GB | 1.2 GB | 600 MB | 300 MB |
| 1.7 B (speech-LLM class) | 6.8 GB | 3.4 GB | 1.7 GB | 850 MB |

(Simple arithmetic; real files add tokenizers, graph metadata and sometimes duplicated weights, see §6.)
Activations are small for streaming models (one chunk at a time plus caches) but grow with input
length for offline attention models: self-attention over $T$ frames stores a $T \times T$ score
matrix per head. A 30 s utterance at 25 frames/s (40 ms after 4x subsampling) is only 750 frames, but
Whisper's encoder always processes 1500 positions (30 s at 20 ms) whatever the input length.

### 2.2 Compute and real-time factor
The real-time factor $\text{RTF} = t_\text{compute} / t_\text{audio}$ (and its inverse, RTFx, Lecture 11)
must be well below 1 on the target core count, with margin for the rest of the app. For a transformer
layer, compute per output frame is roughly $2P_\text{layer}$ FLOPs, so a 30 M-parameter encoder running
at 25 frames/s needs on the order of $2 \cdot 30\text{M} \cdot 25 \approx 1.5$ GFLOP per second of
audio, comfortably within a phone CPU. An autoregressive decoder adds one decoder pass **per output
token** (Lecture 16 measures this), which is why edge systems prefer CTC and transducers, or keep the
AED decoder tiny.

### 2.3 Latency
For a streaming recognizer (Lecture 09) the user-perceived delay is approximately

$$
\text{latency} \approx \underbrace{\text{chunk size}}_\text{algorithmic} + \underbrace{\text{right context}}_\text{look-ahead} + \underbrace{t_\text{compute}(\text{chunk})}_\text{RTF-bound} + \text{endpointing delay}.
$$

On a device the third term is not negligible: if a 320 ms chunk takes 100 ms to process, you added
100 ms. Offline models processed after an endpoint pay the full utterance compute at once.

### 2.4 Power and heat
Energy is roughly proportional to the operations executed and, more so, to the bytes moved from
memory. int8 weights move 4x fewer bytes than fp32; NPUs and DSPs execute int8 matrix multiplies
far more efficiently than a CPU. A model that runs at RTF 0.1 but keeps all cores at 100 % will drain a
battery and get throttled; measure sustained, not peak, performance.

## 3. Which models fit on a device

| Family | Edge examples (2026) | Why it fits | Watch out for |
|---|---|---|---|
| Transducer (RNN-T / TDT) | Zipformer (k2/icefall), NeMo FastConformer transducers, Nemotron streaming | monotonic, natively streaming, tiny prediction network, greedy search is cheap | weaker implicit LM; needs biasing for names |
| CTC | Zipformer-CTC, NeMo CTC, wav2vec2/MMS, Omnilingual ASR CTC | single forward pass, trivially parallel, easy int8 | no LM unless you add one (Lecture 06) |
| NAR attention | Paraformer, SenseVoice | parallel decoding, fast on CPU | mostly Chinese/English/Japanese/Korean/Cantonese |
| Small AED | Moonshine tiny/base, Whisper tiny/base | punctuation, casing, simple to use | AR decoder cost; hallucination loops; Whisper pads to 30 s |

Two details explain much of this table:

- **Whisper pads every input to 30 s**, so a 2 s voice command costs as much encoder compute as 30 s.
  **Moonshine** (Jeffries et al., 2024) removes this: it uses rotary position embeddings and was trained
  on variable-length segments without zero padding. Its abstract reports a 5x reduction in compute
  versus Whisper tiny.en for a 10 s segment, with no increase in WER on standard evaluation sets.
- **Transducers stream for free** once the encoder is chunked (Lecture 05 and the
  `chunk_attention_mask` of Lecture 09); there is no beam over a long autoregressive decoder.

## 4. Runtimes and toolchains

```mermaid
flowchart LR
  A[PyTorch / NeMo / icefall checkpoint] --> B[ONNX export]
  A --> C[ggml conversion]
  A --> D[MLX / Core ML conversion]
  A --> E[TensorRT engine]
  B --> F[sherpa-onnx<br/>C++, Python, Android, iOS, WASM, NPUs]
  B --> G[ONNX Runtime<br/>any app]
  C --> H[whisper.cpp<br/>CPU, Metal, Vulkan, CUDA]
  D --> I[Apple silicon<br/>mlx-whisper, parakeet-mlx, Core ML]
  E --> J[NVIDIA Jetson / Riva]
```

**sherpa-onnx** (k2-fsa, Apache-2.0). One C++ core with bindings for C, Python, JavaScript, Java,
C#, Kotlin, Swift, Go, Dart, Rust and Pascal, plus WebAssembly, per its README. Runs on x86/ARM/RISC-V
Linux, macOS, Windows, Android, iOS, HarmonyOS, Raspberry Pi and NVIDIA Jetson (CPU and GPU), with
NPU backends (Rockchip RKNN, Qualcomm QNN, Ascend, Axera, Intel OpenVINO). Besides ASR it ships VAD
(Silero, TEN-VAD), keyword spotting, speaker diarization/identification, punctuation, language ID and
TTS. Its `asr-models` release hosts hundreds of ready archives: streaming and offline Zipformer
transducers and CTC, Paraformer, SenseVoice, Whisper, Moonshine (v1 and the 2026 quantized v2
exports), NeMo FastConformer/Parakeet/Canary/Nemotron exports, Omnilingual ASR CTC, and more.
Python API in one line per family: `sherpa_onnx.OfflineRecognizer.from_transducer(...)`,
`from_paraformer`, `from_sense_voice`, `from_whisper`, `from_moonshine`, `from_nemo_ctc`,
`from_zipformer_ctc`, ...; streaming models use `sherpa_onnx.OnlineRecognizer`.

**whisper.cpp** (ggml-org, MIT). Plain C/C++ Whisper inference on the ggml tensor library: ARM NEON,
Accelerate, Metal and Core ML on Apple silicon, AVX on x86, Vulkan, CUDA, ROCm, OpenVINO and more.
Models are converted to the ggml format and can be integer-quantized:

```bash
./build/bin/quantize models/ggml-base.en.bin models/ggml-base.en-q5_0.bin q5_0
./build/bin/whisper-cli -m models/ggml-base.en-q5_0.bin -f samples/jfk.wav   # 16-bit WAV input
```

It inherits Whisper's strengths (99 languages, punctuation) and costs (30 s windows, AR decoder).
Optional Core ML export of the encoder runs it on the Apple Neural Engine.

**Apple silicon.** MLX ports such as `mlx-whisper` and `parakeet-mlx` run on the unified-memory GPU;
Core ML runs on the Neural Engine. Community MLX ports of 2026 models appear within days (for
example of Granite Speech 4.1 NAR, Lecture 16); check the license and who converted the weights.

**NVIDIA Jetson.** TensorRT engines (via NVIDIA Riva or NeMo export) give the best Jetson throughput;
sherpa-onnx also runs on Jetson Orin NX and Nano with CPU or GPU.

**Rule of thumb.** Pick the runtime that already ships your target model on your target platform.
Re-implementing a model in a new runtime is weeks of work; picking a different pre-exported model is
an afternoon.

## 5. Export and quantization

### 5.1 PyTorch → ONNX
ONNX is a serialized computation graph with typed, possibly symbolic shapes. Exporting means running
(tracing) the model once and recording every operation. Three things go wrong in practice:

1. **Shapes baked as constants.** Anything computed from `x.shape` must stay symbolic, or the graph
   will only accept the example length. Mark the time axis as dynamic and always test other lengths.
2. **Python control flow** on tensor values is frozen at trace time (an `if` on the input picks one
   branch forever). Streaming state machines and decoders are usually exported as separate graphs
   (sherpa-onnx's Moonshine export has `preprocess`, `encode`, `uncached_decode`, `cached_decode`;
   transducers have `encoder`, `decoder`, `joiner`) and the search loop lives in C++.
3. **Training-only behaviour** (dropout, SpecAugment) must be off: call `model.eval()`.

Recent PyTorch versions export through `torch.export` by default (`torch.onnx.export(..., dynamo=True)`,
which needs the `onnxscript` package); the older TorchScript exporter is still available with
`dynamo=False` and uses `dynamic_axes` instead of `dynamic_shapes`. The notebook tries the first and
falls back to the second.

### 5.2 Dynamic vs static int8
Uniform affine quantization maps a real value $x$ to an 8-bit integer

$$
q = \operatorname{clip}\!\Big(\operatorname{round}\big(\tfrac{x}{s}\big) + z,\ q_\text{min},\ q_\text{max}\Big),\qquad \hat x = s\,(q - z),
$$

with scale $s$ and zero point $z$ ($z=0$ for symmetric weights).

- **Dynamic** quantization (ONNX Runtime `quantize_dynamic`): weights are quantized offline; activation
  scales are computed **at run time** for each input. No calibration data, very robust, the usual
  choice for transformer ASR exports (sherpa-onnx's `*.int8.onnx` files).
- **Static** quantization: activation ranges are calibrated once on representative audio; faster on
  NPUs/DSPs that need fixed scales, but sensitive to calibration data (and to Vietnamese vs English
  audio if you calibrated on one).
- What to quantize: start with `MatMul` (linear layers). Convolutions, the subsampling front end,
  LayerNorm and the final projection are often kept in float (Lecture 13).

### 5.3 Code walkthrough: the sherpa adapter
The repo wraps every engine behind one `transcribe(audio) -> Transcript` interface (Lecture 00). The
sherpa-onnx adapter is ten lines:

```python
# src/modern_asr/backends/engines.py
class SherpaTranscriber(BaseTranscriber):
    """sherpa-onnx offline recognizer. options: factory (e.g. from_transducer, from_whisper,
    from_paraformer, from_sense_voice, from_nemo_ctc) + kwargs (model file paths, num_threads...)."""

    name = "sherpa"

    def __init__(self, model_id: str = "", **options: Any) -> None:
        super().__init__(model_id, **options)
        import sherpa_onnx

        factory = getattr(sherpa_onnx.OfflineRecognizer, options.get("factory", "from_transducer"))
        self.recognizer = factory(**options.get("kwargs", {}))

    def _run(self, audio: np.ndarray, language: str | None) -> Transcript:
        stream = self.recognizer.create_stream()
        stream.accept_waveform(self.sample_rate, audio)
        self.recognizer.decode_stream(stream)
        return Transcript(text=stream.result.text.strip(), language=language)
```

- `factory` is the *name* of a class method of `OfflineRecognizer`, so one adapter covers every model
  family: `from_transducer` for Zipformer, `from_moonshine` for Moonshine, and so on. `kwargs` are
  passed verbatim (file paths, `num_threads`, `decoding_method`, hotwords...).
- A **stream** holds per-utterance state; the recognizer (the loaded ONNX sessions) is shared. You can
  create many streams and decode them together with `decode_streams` for batching.
- `accept_waveform(sample_rate, samples)` takes float32 mono audio; sherpa-onnx computes the
  features itself, so feature extraction matches the export exactly (a classic source of silent WER
  loss when you reimplement it).
- Timing and RTFx come for free from `BaseTranscriber.transcribe` (wall-clock around `_run`).

The registry entry is a template you fill with the paths of a downloaded archive:

```yaml
# src/modern_asr/configs/models.yaml
zipformer-vi-sherpa:
  backend: sherpa
  options:
    factory: from_transducer
    kwargs: {encoder: TODO, decoder: TODO, joiner: TODO, tokens: TODO, num_threads: 4}
```

### 5.4 Code walkthrough: what the exporter must keep symbolic
Our toy `ConformerCTC` (Lecture 03) computes positions and the padding mask from the runtime length:

```python
# src/modern_asr/models/conformer.py  (ConformerCTC.forward)
x, out_len = self.subsample(feats, lengths)
T = x.shape[1]
x = x + sinusoidal_positions(T, x.shape[-1], x.device)
pad_mask = torch.arange(T, device=x.device)[None, :] >= out_len[:, None]
```

`T` must become a symbolic dimension in the graph; if the exporter froze it, every input of another
length would fail or, worse, be silently wrong. The notebook declares the time axis dynamic and checks
PyTorch vs ONNX Runtime outputs on five utterances of different lengths.

## 6. On-device pipelines: VAD, keyword spotting, streaming

```mermaid
flowchart LR
  M[mic 16 kHz] --> V{VAD}
  V -- silence --> M
  V -- speech --> K{keyword spotter?}
  K -- wake word --> S[streaming transducer]
  K -- no --> M
  S --> P[partials on screen]
  S --> E{endpoint}
  E --> F[final text, optional punctuation]
```

- A **VAD** (Silero, TEN-VAD; both shipped by sherpa-onnx) gates everything: most of the day the mic
  hears silence, and running ASR on silence wastes battery and invites hallucinations (Lecture 10).
- A **keyword spotter** is a tiny always-on transducer constrained to a keyword list; the large model
  wakes up only after it fires.
- For live text use a **streaming** model (`sherpa_onnx.OnlineRecognizer`, streaming Zipformer or NeMo
  cache-aware FastConformer exports) rather than re-decoding an offline model (Lecture 09).
- Offline models are fine for "press, speak, release" interactions: decode once at the endpoint.

## 7. Lab

The notebook [`notebooks/15_edge.ipynb`](../../notebooks/15_edge.ipynb) runs entirely on CPU:

1. **Vietnamese Zipformer in sherpa-onnx.** Downloads
   `sherpa-onnx-zipformer-vi-30M-int8-2026-02-09.tar.bz2` (26 MB) from the
   [sherpa-onnx `asr-models` release](https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models),
   an int8 export of [hynt/Zipformer-30M-RNNT-6000h](https://huggingface.co/hynt/Zipformer-30M-RNNT-6000h).
   Builds `SherpaTranscriber(factory="from_transducer", kwargs={encoder, decoder, joiner, tokens,
   num_threads})`, transcribes 20 FLEURS-vi test utterances with 1 and 4 threads, reports WER/CER/RTFx.
2. **Moonshine tiny, two runtimes.** The int8 ONNX export (`sherpa-onnx-moonshine-tiny-en-int8`,
   `from_moonshine`) vs the float32 PyTorch model `UsefulSensors/moonshine-tiny` in `transformers`
   (following its model card: cap generation at ~6.5 tokens per second of audio), on 20 LibriSpeech
   test-clean utterances.
3. **Export your own model.** Trains the toy Conformer-CTC on ToneSpeech for 300 steps (~1 min),
   exports to ONNX with a dynamic time axis, checks parity with ONNX Runtime, quantizes with
   `quantize_dynamic(..., op_types_to_quantize=["MatMul"])`, and compares size, latency and greedy
   outputs.

Equivalent CLI (after filling the `zipformer-vi-sherpa` paths in `configs/models.yaml`):

```bash
masr bench -m zipformer-vi-sherpa -d fleurs-vi --limit 200
masr bench -m whisper-large-v3-turbo-ct2-int8 -d fleurs-vi --limit 200   # compare WER vs RTFx vs RAM
masr bench -m hf:UsefulSensors/moonshine-tiny -d librispeech-test-clean --limit 20
```

**Our runs** (Apple-silicon laptop CPU, 10 cores, 2026-12-18; batch size 1; three runs, RTFx ranges show
how much background load alone moves speed; WER was identical across runs):

| Model | Data (20 utts) | WER | CER | RTFx |
|---|---|---|---|---|
| zipformer-vi-30M int8, 1 thread | FLEURS-vi test, 239 s | 7.4 % | 4.2 % | 87-120 |
| zipformer-vi-30M int8, 4 threads | same | 7.4 % | 4.2 % | 110-185 |
| moonshine-tiny int8 ONNX (sherpa), 4 threads | LibriSpeech test-clean, 543 s | 5.8 % | 2.4 % | 64-97 |
| moonshine-tiny fp32 PyTorch, 4 threads | same | 6.3 % | 2.5 % | 46-78 |

For scale: this repo measured `whisper-tiny` at 72 % WER on 20 FLEURS-vi utterances on CPU. The
int8 and fp32 Moonshine transcripts were identical (after normalization) on 10 of 20 utterances. The
toy export matched PyTorch to ~5e-6; int8 shrank the file from 2.4 MB to 1.1 MB with identical greedy
outputs on 64/64 toy utterances and no speed gain at this tiny size.

**Do not over-read the Vietnamese number.** The Zipformer's model card lists FLEURS among its training
sets, so FLEURS test may not be held out. Use the lab for mechanics and your own audio for decisions.

## 8. Common pitfalls
- **Wrong sample rate or dtype.** sherpa-onnx resamples if you pass the true rate; passing int16 samples
  or the wrong rate silently destroys WER. The repo's `load_audio` returns 16 kHz float32.
- **Judging speed on the wrong machine.** A 10-core laptop is not a 2-vCPU Colab VM, a Raspberry Pi or a
  phone under thermal throttling. Measure on the target, warm up first, repeat, report threads.
- **More threads ≠ faster.** Thread scaling is sub-linear for small models and batch size 1; on 2 vCPUs
  4 threads oversubscribe the CPU. Sweep `num_threads`.
- **Comparing un-normalized text.** The Vietnamese Zipformer outputs UPPERCASE without punctuation and
  writes numbers as words ("NĂM" for "5"); Moonshine outputs cased, punctuated text. Score with the
  same normalizer on both sides (`normalize_vi` / `normalize_en`), and decide on numbers (TN/ITN).
- **Exported graph only works for one length.** Always run a parity check on several input lengths
  after export (the notebook's max-abs-diff cell).
- **Assuming "int8" means "4x smaller download".** The Moonshine int8 archive holds two decoder graphs
  (uncached and cached) with duplicated weights, so it is not smaller than the fp32 checkpoint.
- **Licenses.** Edge model zoos mix licenses: the 30M Vietnamese Zipformer is CC BY-NC-ND 4.0
  (non-commercial, no derivatives), Moonshine is MIT, many sherpa-onnx exports inherit the upstream
  license. Check before you ship.
- **Hallucination on silence.** Small AED models (Whisper, Moonshine) can loop or invent text on
  silence or very short inputs: gate with a VAD and cap generated tokens per second of audio.

## 9. Exercises
1. ★ **Thread sweep.** Measure RTFx of the Vietnamese Zipformer for `num_threads` ∈ {1, 2, 4, 8} on your
   machine and on a free Colab VM. Where does scaling stop?
   <details><summary>Hint</summary>Recreate the transcriber per thread count; warm up once; report the
   median of 3 runs. Check <code>os.cpu_count()</code>.</details>
2. ★★ **Padding cost.** Crop one LibriSpeech utterance to 2, 5, 10, 20, 30 s and time Moonshine tiny
   (ONNX) and `whisper-tiny` on each crop. Plot compute time vs duration.
   <details><summary>Hint</summary>Whisper's curve should have a large constant term (30 s encoder
   window); Moonshine's should start near zero and grow with duration.</details>
3. ★★ **Streaming first-partial latency.** Download a streaming Zipformer from the `asr-models`
   release, feed it 100 ms chunks with `sherpa_onnx.OnlineRecognizer`, and measure the time from the
   start of a word to its first partial. Compare with Whisper + LocalAgreement (`StreamingSession`,
   Lecture 09) on the same CPU.
   <details><summary>Hint</summary>Read the archive's file names before writing the factory call; the
   sherpa-onnx Python examples folder has a streaming-from-file script.</details>
4. ★★ **VAD gating.** Concatenate 10 FLEURS-vi utterances with 3 s of silence (plus a little noise)
   between them. Transcribe the whole file (a) directly and (b) after sherpa-onnx's Silero VAD
   (`silero_vad.onnx` from the same release). Compare WER, compute and insertions.
   <details><summary>Hint</summary>Insertions in silence are the signature of hallucination; count
   them with <code>word_counts(...).insertions</code>.</details>
5. ★★ **What else to quantize.** In the notebook's export section, quantize with
   `op_types_to_quantize=["MatMul", "Conv"]` and with the default (all supported ops). Report size,
   latency, parity and symbol error rate.
   <details><summary>Hint</summary>Dynamic Conv quantization maps to <code>ConvInteger</code>, which
   is not equally fast on every execution provider. Measure, don't assume.</details>
6. ★★★ **whisper.cpp quantization ladder.** Build whisper.cpp, quantize `ggml-base` to q8_0 and q5_0,
   and benchmark f16 / q8_0 / q5_0 on 100 FLEURS-vi utterances (WER, RTFx, peak RAM).
   <details><summary>Hint</summary><code>whisper-cli</code> reads 16-bit WAV; write each utterance
   with <code>soundfile.write(..., subtype="PCM_16")</code> and pass <code>-l vi</code>.</details>
7. ★★ **Registry entry.** Fill the `zipformer-vi-sherpa` paths in `configs/models.yaml` and run
   `masr bench -m zipformer-vi-sherpa -d fleurs-vi --limit 200` next to
   `whisper-large-v3-turbo-ct2-int8`. Make a WER vs RTFx vs RAM table.
   <details><summary>Hint</summary>Use absolute paths; RAM: <code>/usr/bin/time -v</code> on Linux
   ("Maximum resident set size").</details>
8. ★★★ **In the browser.** Build the sherpa-onnx WebAssembly ASR demo with a small model and measure
   RTF in two browsers on the same laptop.
   <details><summary>Hint</summary>Start from the WebAssembly section of the sherpa-onnx docs; serve
   the files over HTTP, not <code>file://</code>.</details>

## 10. Check your understanding
1. Why does a 2 s voice command cost Whisper about as much encoder compute as a 30 s recording, and how does Moonshine avoid this?
2. A 600 M-parameter model must fit in 1 GB of RAM together with the app. Which precisions are candidates?
3. What does dynamic int8 quantization compute at run time that static quantization computes ahead of time?
4. Why are transducer decoders exported as several ONNX graphs with the search loop in C++, rather than one graph?
5. Your exported ONNX model matches PyTorch on the example input but fails on longer audio. What is the most likely cause?
6. Why can 4 threads be slower than 1 on a free Colab VM?

<details><summary>Answers</summary>

1. Whisper's feature extractor pads (or trims) every input to 30 s, so the encoder always processes 1500
   positions. Moonshine is trained on variable-length segments without zero padding and uses rotary
   position embeddings, so its encoder cost scales with the input length.
2. fp32 (2.4 GB) and fp16 (1.2 GB) do not fit; int8 (~600 MB) fits with little room; 4-bit (~300 MB)
   leaves room for activations and the app. Then measure the WER cost.
3. The activation scale (and zero point) for each tensor, from the actual input values. Static
   quantization fixes them from calibration data.
4. The search (greedy or beam, blank handling, stopping) is data-dependent control flow that tracing
   would freeze; exporting the encoder, prediction network and joiner separately keeps each graph
   static and lets the runtime run any search algorithm and keep streaming state.
5. A shape computed from the input (for example the sequence length used for positions or masks) was
   baked in as a constant during export: the time axis was not declared dynamic.
6. Free Colab VMs expose 2 vCPUs; 4 threads oversubscribe them, adding contention and context switches
   without extra compute.
</details>

## 11. Further reading
- ⭐ k2-fsa (2026). *sherpa-onnx: speech-to-text, text-to-speech, VAD, KWS... with ONNX Runtime, on device.* GitHub. https://github.com/k2-fsa/sherpa-onnx · pre-trained models: https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models · docs: https://k2-fsa.github.io/sherpa/onnx/
- ⭐ Jeffries, N., King, E., Kudlur, M., Nicholson, G., Wang, J., Warden, P. (2024). *Moonshine: Speech Recognition for Live Transcription and Voice Commands.* arXiv. https://arxiv.org/abs/2410.15608
- Yao, Z., Guo, L., Yang, X., Kang, W., Kuang, F., Yang, Y., Jin, Z., Lin, L., Povey, D. (2024). *Zipformer: A faster and better encoder for automatic speech recognition.* ICLR 2024. https://arxiv.org/abs/2310.11230
- ggml-org (2026). *whisper.cpp: port of OpenAI's Whisper model in C/C++.* GitHub. https://github.com/ggml-org/whisper.cpp
- Jacob, B., Kligys, S., Chen, B., et al. (2018). *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference.* CVPR 2018. https://arxiv.org/abs/1712.05877
- ONNX Runtime. *Quantize ONNX models* (dynamic vs static quantization). https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html
- PyTorch. *torch.onnx: exporting a model to ONNX.* https://docs.pytorch.org/docs/stable/onnx.html
- Model card: hynt (2025). *Zipformer-30M-RNNT-6000h* (Vietnamese, CC BY-NC-ND 4.0). https://huggingface.co/hynt/Zipformer-30M-RNNT-6000h

## Vietnamese corner
- **Ready-made Vietnamese edge models** on the sherpa-onnx `asr-models` release (Dec 2026):
  `sherpa-onnx-zipformer-vi-30M-int8-2026-02-09` (26 MB archive; float32 version 95 MB),
  `sherpa-onnx-zipformer-vi-int8-2025-04-20` (60 MB; float32 version 256 MB) and
  `sherpa-onnx-moonshine-base-vi-quantized-2026-02-27` (107 MB, Moonshine v2 export, `from_moonshine_v2`).
  Check each upstream license; the 30M Zipformer's is non-commercial.
- **Output conventions differ from references.** The Zipformer writes uppercase, no punctuation and
  spells numbers out ("CHUỖI THUA NĂM TRẬN" for "chuỗi thua 5 trận"); English names are transliterated
  by ear ("SPRING BOOK" for "Springboks", "TIVI" for "T. rex"). `normalize_vi` fixes case, NFC and tone
  placement, but not numbers or loanwords: decide a TN/ITN policy (docs/vietnamese.md) before comparing
  models.
- **Tone placement.** Uppercase output still carries tone marks ("HÓA"); `normalize_vi` lowercases and
  maps "hoá/hóa"-style variants to one convention, so a model is not penalized for spelling style.
- **Dialects and domain.** A 6000 h model trained largely on read and broadcast speech can still
  struggle with Southern/Central call-centre audio. Report WER per region and per domain.
- **Data contamination.** Many Vietnamese community models list FLEURS, VIVOS or Common Voice in their
  training data. Before trusting a public test set, read the model card's data section.

← [Lecture 14](../14_serving/README.md) · [Course index](../README.md) · [Lecture 16](../16_frontier/README.md) →
