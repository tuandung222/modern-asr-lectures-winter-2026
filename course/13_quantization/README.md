# Lecture 13 · Quantization & efficiency

> **Level** intermediate · **Time** ~2.5 h (reading + lab) ·
> **Prerequisites** Lecture 04, 11 · **Runtime** GPU (T4 is enough; CPU fallback) · _Last updated: 2026-12-18 23:20 (GMT+7)_

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/13_quantization.ipynb)

## Learning objectives
- **Explain** what can be quantized in an ASR model (weights, activations, KV cache) and why each helps a different bottleneck.
- **Derive** affine int8 quantization and its error, and contrast int8, int4 and FP8.
- **Map** formats to engines: CTranslate2, ONNX Runtime, GGUF/whisper.cpp, PyTorch, vLLM.
- **Measure** WER delta, RTFx and memory together, on English and Vietnamese, at a stated batch size.
- **Apply** PyTorch dynamic int8 quantization to a Whisper model and read the trade-off honestly.

## 1. Motivation
After lecture 12 you have a model that is accurate enough. Now it must be cheap enough: fit on the
GPU you can afford, run on a CPU fleet or a phone, or serve 10× more users per GPU. Quantization,
storing and computing with fewer bits, is the first lever. It is also the one most often applied
blindly: "int8 is free" is true on clean English often enough that people stop measuring, and false
on accented, noisy or Vietnamese speech often enough to hurt. This lecture is about measuring it.

## 2. Where the time and memory go
An ASR model at inference has three kinds of tensors:

| Tensor | Size driver | Bottleneck it affects |
|---|---|---|
| **Weights** | parameter count × bytes per parameter | memory capacity; memory bandwidth when batch is small |
| **Activations** | batch × sequence length × width | compute (matrix multiplies) when batch/sequence is large |
| **KV cache** (autoregressive decoders) | batch × layers × tokens × width | memory capacity and bandwidth during decoding |

Two regimes matter for speech:
- **Encoder: compute-bound.** A Whisper encoder processes 1500 frames per 30 s window in one pass;
  big matrix multiplies, high arithmetic intensity. Lower-precision *arithmetic* (int8 or FP8
  activations and weights, W8A8) speeds it up.
- **Autoregressive decoder at small batch: memory-bound.** Each new token reads every decoder weight
  once for a few vectors of work. Fewer *bytes per weight* (weight-only W8A16 or W4A16) speeds it up
  even if the math stays in fp16. This is why Whisper turbo (4 decoder layers instead of 32) and
  distil-Whisper are fast: they shrink the memory-bound part.

**KV cache, worked example.** An AED decoder caches self-attention keys/values per generated token
and cross-attention keys/values over the encoder output. For Whisper large (32 decoder layers,
width 1280, 1500 encoder frames; sizes from the Whisper paper, Table 1) in fp16, the cross-attention
cache per sequence is

$$ 2\ (\text{K,V}) \times 32\ \text{layers} \times 1500 \times 1280 \times 2\ \text{bytes} \approx 246\ \text{MB}. $$

With the 4-layer turbo decoder it is one eighth of that (~31 MB). At 64 concurrent requests the
difference is ~15.7 GB vs ~2 GB, which is why KV-cache precision (FP8 KV in vLLM) and decoder depth
matter for serving, not only weight size.

## 3. The math of quantization
**Affine (asymmetric) quantization** of a real value $x$ to $b$-bit integers with scale $s>0$ and
zero-point $z$:

$$ q = \operatorname{clamp}\!\left(\left\lfloor \frac{x}{s} \right\rceil + z,\ q_{\min},\ q_{\max}\right), \qquad \hat{x} = s\,(q - z). $$

For values inside the representable range the rounding error is at most $s/2$; values outside are
clipped, which is usually worse. **Symmetric** quantization fixes $z=0$ and $s = \max|x| / (2^{b-1}-1)$,
e.g. $\max|x|/127$ for int8.

**Granularity.** One scale per tensor is cheap but a single outlier inflates $s$ for everyone.
Per-channel scales (one per output row of $W$) are the default for weights; **group-wise** scales
(e.g. one per 128 weights) make 4-bit weights usable (GPTQ, AWQ, GGUF k-quants).

**When are scales computed?**
- *Weights*: offline, once.
- *Activations*: **dynamically** (per batch at runtime, no calibration; PyTorch `quantize_dynamic`,
  ONNX Runtime dynamic, CTranslate2 int8) or **statically** (from a calibration set, faster but
  sensitive to the calibration data matching production audio).

**Floating-point formats.** FP8 keeps an exponent, so it handles a wide dynamic range without
per-channel tricks. Micikevicius et al. (2022) define E4M3 (max 448, used for weights/activations)
and E5M2 (max 57344, used for gradients). Hopper-class GPUs execute FP8 matrix multiplies natively.

| Format | Bytes/weight | Typical use | Notes |
|---|---|---|---|
| fp32 | 4 | training master weights, CPU reference | baseline |
| fp16 / bf16 | 2 | default GPU inference | bf16 needs Ampere or newer for speed |
| int8 (W8A8) | 1 | CPU inference, GPU encoders | needs activation scales |
| int8 weight-only (W8A16) | 1 | memory-bound decoders | math stays fp16 |
| FP8 (E4M3) | 1 | H100/H200 serving | native tensor-core support on Hopper |
| int4 group-wise (W4A16) | ~0.5 + scales | LLM decoders of speech-LLMs, edge | GPTQ/AWQ/GGUF; measure WER carefully |

## 4. What to quantize, and sensitivity
A useful default ordering, from safest to riskiest (heuristics, not laws; measure):
1. Decoder / LLM linear layers, weight-only int8 → usually close to free.
2. Encoder linear layers, int8 or FP8 with dynamic activation scales.
3. 4-bit weights in the decoder/LLM with group-wise scales.
4. The first and last layers (subsampling convolutions, output projection) and the audio adapter of
   speech-LLMs: often the most sensitive; keep them in higher precision unless you have measured.

Encoders are often more sensitive than decoders. A plausible explanation (a hypothesis, not a
law) is that acoustic errors propagate through every later step, whereas the decoder's implicit
language model can repair small perturbations. **Layer-wise
sensitivity analysis** makes this concrete: quantize one block at a time, measure WER on a held-out
slice, and keep the blocks whose WER delta exceeds your budget in fp16.

## 5. Formats and engines
| Engine | Formats | Where it shines | How |
|---|---|---|---|
| **CTranslate2** (`faster-whisper`) | `float32`, `float16`, `bfloat16`, `int8`, `int8_float16`, `int8_float32`, `int8_bfloat16`, `int16` | Whisper on GPU and CPU, easy wins | `WhisperModel(size, device, compute_type=...)`; quantization happens at load time |
| **ONNX Runtime** | dynamic/static int8 (QDQ), fp16 | CPU fleets; sherpa-onnx exports of Zipformer, Paraformer, SenseVoice, Whisper, Moonshine | `onnxruntime.quantization.quantize_dynamic(in, out, weight_type=QuantType.QInt8)` |
| **GGUF / whisper.cpp** | ggml integer types such as `q8_0`, `q5_0`, `q4_0` | CPU, Apple Metal, Vulkan, mobile | `./build/bin/quantize models/ggml-base.bin models/ggml-base-q5_0.bin q5_0` (whisper.cpp README) |
| **PyTorch** | dynamic int8 (`torch.ao.quantization.quantize_dynamic`, moving to `torchao`) | quick CPU experiments | the lab, section 2 |
| **vLLM** (speech-LLMs, Whisper) | FP8 (W8A8, FP8 KV cache), AWQ / GPTQ W4A16 | high-throughput GPU serving | `vllm serve <model> --quantization fp8`; pre-quantized AWQ/GPTQ checkpoints |
| **TensorRT / TensorRT-LLM**, NeMo | fp16/bf16, int8, FP8; CUDA graphs | NVIDIA production stacks (Whisper, Canary, Parakeet) | engine build per GPU |

For speech-LLMs on vLLM a reasonable starting point is FP8 (on H100/H200) or AWQ/GPTQ W4A16 for the
LLM decoder while keeping the audio encoder in bf16 until you have measured otherwise.

**The faster-whisper reference point.** The faster-whisper README benchmarks large-v2 on 13 minutes of
audio on an RTX 3070 Ti (beam 5): fp16 took 1m03s with 4525 MB of VRAM, int8 took 59s with 2926 MB.
Note the shape of that result: on a GPU, int8 saved **memory** far more than **time** at batch 1.
The same README shows batching (`batch_size=8`) cutting the time to 17 s (fp16): batching is often
a bigger lever than precision.

**Other efficiency levers** (often larger than quantization):
- Smaller or shallower decoders: Whisper turbo, distil-Whisper (Gandhi et al., 2023).
- Frame skipping and heavier subsampling: TDT transducers, 8× subsampling in FastConformer (lecture 05).
- Batching sorted by length; continuous batching in vLLM (lecture 14).
- CUDA graphs and fused kernels (TensorRT, NeMo).
- Speculative decoding for AED models: a small Whisper drafts tokens, the large one verifies.

## 6. Measuring: WER delta, RTFx, memory, at a stated batch size
A quantization result is a row with **all** of:

| Field | Why |
|---|---|
| WER (and CER for VI) on ≥ 2 datasets, incl. a hard/non-English one | deltas differ by data |
| n utterances / hours | 30 utterances cannot resolve a 0.5-point delta (lecture 11) |
| RTFx $=\dfrac{\text{audio seconds}}{\text{compute seconds}}$ | speed, independent of audio length |
| batch size, beam size, GPU/CPU model, threads | RTFx is meaningless without them |
| peak memory (VRAM or RSS) | often the real reason to quantize |
| load time and size on disk | matters for autoscaling and edge |

### Code walkthrough: compute type and RTFx in the repo
```python
# src/modern_asr/backends/engines.py
class FasterWhisperTranscriber(BaseTranscriber):
    """CTranslate2 Whisper. compute_type: float16 | int8_float16 | int8 (course/13 quantization)."""

    def __init__(self, model_id: str, **options: Any) -> None:
        super().__init__(model_id, **options)
        from faster_whisper import WhisperModel

        device = "cuda" if pick_device(options.get("device")) == "cuda" else "cpu"
        compute_type = options.get("compute_type", "float16" if device == "cuda" else "int8")
        self.model = WhisperModel(model_id, device=device, compute_type=compute_type)
```
- The default is `float16` on GPU and `int8` on CPU, the usual sweet spots; the registry entry
  `whisper-large-v3-turbo-ct2-int8` overrides it with `options: {compute_type: int8_float16}`
  (int8 weights, fp16 activations).
- Any option can be overridden per call: `load_backend("faster_whisper:base", compute_type="int8")`.

```python
# src/modern_asr/backends/base.py
def transcribe(self, audio: np.ndarray, *, language: str | None = None) -> Transcript:
    audio = np.ascontiguousarray(audio, dtype=np.float32)
    t0 = time.perf_counter()
    out = self._run(audio, language)
    out.compute_seconds = time.perf_counter() - t0
    out.audio_seconds = audio.size / self.sample_rate
    return out
```
- Every backend is timed the same way, so `Transcript.rtfx = audio_seconds / compute_seconds` is
  comparable across engines. `run_bench` sums both over a dataset before dividing (corpus RTFx).
- The timer covers the *whole* `_run`: for faster-whisper that includes consuming the segment
  generator, which is where decoding actually happens. Timing only the `transcribe()` call of
  faster-whisper (without iterating the segments) measures almost nothing; the lab's worker iterates
  inside the timed region for the same reason.

## 7. Lab
The notebook [`notebooks/13_quantization.ipynb`](../../notebooks/13_quantization.ipynb)
(source: [`notebooks/py/13_quantization.py`](../../notebooks/py/13_quantization.py)):

1. **Data.** 30 FLEURS-vi + 30 LibriSpeech test-clean utterances via `iter_dataset`.
2. **Isolated runs.** Each faster-whisper configuration runs in a fresh subprocess (so memory numbers
   are not polluted by the previous run's allocator cache, and a CUDA-library failure cannot crash the
   notebook). The worker transcribes a float32 NumPy array at 16 kHz with greedy decoding
   (`beam_size=1`, `temperature=0.0`) and reports per-utterance compute time, peak RSS and, when `nvidia-smi` can see it,
   per-process VRAM.
3. **Grid.** GPU: `base` at `float16`, `int8_float16`, `int8`; `large-v3-turbo` at `float16`,
   `int8_float16`; plus `base` on CPU at `int8`. CPU-only machines: `tiny` at `float32` and `int8`.
   If CTranslate2 cannot load cuDNN/cuBLAS on your machine, the notebook says so and keeps the CPU rows.
4. **Table + plot.** WER (VI, EN), RTFx (VI, EN), VRAM, RSS, size on disk; WER vs RTFx scatter.
5. **PyTorch dynamic int8.** `quantize_dynamic(whisper_tiny, {nn.Linear}, dtype=torch.qint8)` on CPU
   (falls back to torchao's `quantize_` if `torch.ao.quantization` is unavailable); state-dict size,
   RTFx and WER on 10 VI + 10 EN utterances.

What to expect (not measured in this repo; results vary with hardware): size on disk is identical
for all CTranslate2 compute types of one model, because the published conversions are float16 and
CTranslate2 quantizes at load; int8 variants use less memory; GPU speed differences at batch 1 are
smaller than the memory differences.

One CPU-only dry run of the notebook (Apple-silicon laptop, `tiny`, 30 + 30 utterances, greedy,
`temperature=0.0`; a single run, so read it as an illustration) gave a useful warning: `int8` was
*not* faster than `float32` there (RTFx 56 vs 60 on FLEURS-vi), cost ~0.1 WER points on LibriSpeech,
and cost ~11 points on FLEURS-vi (73.1% vs 62.1%). With faster-whisper's default temperature
fallback, an earlier run showed only about a one-point VI gap: the fallback re-decodes degenerate
segments and hides part of the quantization damage, at the price of extra decoding passes. This is
exactly the "free on English, not free on Vietnamese" pattern this lecture warns about; x86 servers
and larger models may behave differently, so measure your own. For the PyTorch part, the whisper-tiny state
dict went from 151 MB (fp32) to 122 MB (int8) in that dry run, not 4× smaller: about half of
whisper-tiny's parameters are the token embedding (51,865 × 384), which `quantize_dynamic` leaves in
fp32, and the tied output projection gets its own int8 copy. Runtime on a T4 is roughly 10 minutes,
most of it in downloads and the CPU rows.

Equivalent CLI runs (larger, for real conclusions):

```bash
masr bench -m whisper-large-v3-turbo-ct2-int8 -d fleurs-vi --limit 300      # int8_float16
masr bench -m faster_whisper:large-v3-turbo -d fleurs-vi --limit 300         # float16 on GPU
masr bench -m faster_whisper:large-v3-turbo -d librispeech-test-clean --limit 300
```

## 8. Common pitfalls
- **Measuring speed but not WER** (or WER only on LibriSpeech). Always include a hard or non-English set.
- **Timing a lazy generator.** faster-whisper's `transcribe` returns a generator; time the loop that
  consumes it.
- **No warm-up.** The first call includes CUDA context creation, kernel selection and memory pool
  growth; warm up before timing.
- **Non-deterministic "greedy" runs.** faster-whisper (like OpenAI's Whisper) falls back to sampling
  at higher temperatures when a segment looks degenerate; two runs of the same configuration can then
  differ by a point of WER. Pass `temperature=0.0` when comparing precisions.
- **Comparing different batch or beam sizes.** A "2× faster" int8 that also switched from beam 5 to
  greedy measures the beam, not the precision.
- **Reading VRAM from PyTorch for a non-PyTorch engine.** `torch.cuda.max_memory_allocated()` does not
  see CTranslate2 or ONNX Runtime allocations; use `nvidia-smi` per process, in a fresh process.
- **Expecting disk savings from `compute_type`.** CTranslate2 converts at load time; convert with
  `--quantization int8` if you need a smaller download.
- **CUDA library mismatches.** Recent CTranslate2 wheels need CUDA 12 + cuDNN 9; an "unable to load
  libcudnn" error is an environment issue, not a model issue (see the faster-whisper README).
- **Static calibration on the wrong audio.** Calibrating activation ranges on clean read speech and
  deploying on telephone audio clips activations; use production-like calibration data.
- **Quantizing the audio adapter / first layers of a speech-LLM blindly.** Small parts with outsized
  sensitivity; keep them in bf16 unless measured.

## 9. Exercises
1. ★ Fill the table {float16, int8_float16, int8} × {LibriSpeech clean, FLEURS-vi} for
   `large-v3-turbo` with 300 utterances each: WER, RTFx, VRAM. Is the VI delta larger than the EN delta?
   <details><summary>Hint</summary>Use the lab's worker with `N_PER_SET = 300`, or
   `masr bench -m faster_whisper:large-v3-turbo` with `load_backend(..., compute_type=...)` in Python.
   Report a bootstrap confidence interval for each delta (lecture 11).</details>
2. ★ Repeat the GPU rows with `beam_size=5` and with faster-whisper's `BatchedInferencePipeline`
   (`batch_size=8`). Which lever moves RTFx more: precision, beam, or batch?
3. ★★ Layer-wise sensitivity: with PyTorch dynamic quantization, quantize only the encoder, then only
   the decoder of `whisper-tiny`. Which half causes more WER change on FLEURS-vi?
   <details><summary>Hint</summary>`quantize_dynamic(model.model.encoder, {nn.Linear}, dtype=torch.qint8)`
   returns a quantized copy of the submodule; assign it back to `model.model.encoder`.</details>
4. ★★ Export `whisper-base` to GGUF with whisper.cpp at `q8_0`, `q5_0` and `q4_0`; compare file
   size, CPU RTFx and FLEURS-vi WER with the CTranslate2 int8 row.
5. ★★★ Serve Qwen3-ASR in vLLM in bf16 vs `--quantization fp8` on an H100; measure WER on FLEURS-vi and
   throughput at 64 concurrent requests (reuse the load tester from lecture 14).
   <details><summary>Hint</summary>Point the `remote` backend at each server
   (`qwen3-asr-1.7b` in the registry uses `base_url`), and keep the client, audio set and concurrency
   identical between the two runs.</details>

## 10. Check your understanding
1. Why does weight-only quantization speed up a batch-1 autoregressive decoder but help much less for
   the encoder?
2. With symmetric int8 and $\max|W| = 0.254$, what is the scale, and what is the maximum rounding
   error for in-range weights?
3. Why is the disk size of a faster-whisper model the same for `float16` and `int8`?
4. Which two numbers must accompany every RTFx you report?
5. Why can quantization cost nothing on LibriSpeech and something on Vietnamese?

<details><summary>Answers</summary>

1. At batch 1 the decoder is memory-bound: each token reads all decoder weights for very little
   arithmetic, so fewer bytes per weight means proportionally less time. The encoder is compute-bound
   (1500 frames at once), so only lower-precision arithmetic (W8A8, FP8) speeds it up.
2. $s = 0.254 / 127 = 0.002$; maximum rounding error $s/2 = 0.001$.
3. The published CTranslate2 conversions are stored in float16 and quantized to the requested
   `compute_type` when loaded; savings appear in memory and speed, not in the download.
4. The batch size (and beam size), and the hardware (GPU/CPU model, threads).
5. A likely explanation: on clean read English the model's predictions are confident, so small
   weight perturbations rarely flip a token; on Vietnamese a mostly-English-trained model makes
   lower-confidence predictions (tones, several byte-level tokens per syllable), where the same
   perturbation flips more outputs. Only measurement on your data settles it.
</details>

## 11. Further reading
- ⭐ Nagel, M., Fournarakis, M., Amjad, R. A., Bondarenko, Y., van Baalen, M., Blankevoort, T. (2021).
  *A White Paper on Neural Network Quantization*. [arXiv:2106.08295](https://arxiv.org/abs/2106.08295)
- Jacob, B., et al. (2018). *Quantization and Training of Neural Networks for Efficient
  Integer-Arithmetic-Only Inference*. CVPR 2018. [arXiv:1712.05877](https://arxiv.org/abs/1712.05877)
- Dettmers, T., Lewis, M., Belkada, Y., Zettlemoyer, L. (2022). *LLM.int8(): 8-bit Matrix
  Multiplication for Transformers at Scale*. NeurIPS 2022. [arXiv:2208.07339](https://arxiv.org/abs/2208.07339)
- Frantar, E., Ashkboos, S., Hoefler, T., Alistarh, D. (2022). *GPTQ: Accurate Post-Training
  Quantization for Generative Pre-trained Transformers*. ICLR 2023. [arXiv:2210.17323](https://arxiv.org/abs/2210.17323)
- Lin, J., et al. (2023). *AWQ: Activation-aware Weight Quantization for LLM Compression and
  Acceleration*. MLSys 2024. [arXiv:2306.00978](https://arxiv.org/abs/2306.00978)
- Xiao, G., Lin, J., Seznec, M., Wu, H., Demouth, J., Han, S. (2022). *SmoothQuant: Accurate and
  Efficient Post-Training Quantization for Large Language Models*. ICML 2023. [arXiv:2211.10438](https://arxiv.org/abs/2211.10438)
- Micikevicius, P., et al. (2022). *FP8 Formats for Deep Learning*. [arXiv:2209.05433](https://arxiv.org/abs/2209.05433)
- ⭐ Gandhi, S., von Platen, P., Rush, A. M. (2023). *Distil-Whisper: Robust Knowledge Distillation via
  Large-Scale Pseudo Labelling*. [arXiv:2311.00430](https://arxiv.org/abs/2311.00430)
- Radford, A., et al. (2022). *Robust Speech Recognition via Large-Scale Weak Supervision*. ICML 2023.
  [arXiv:2212.04356](https://arxiv.org/abs/2212.04356)
- Engine docs: faster-whisper https://github.com/SYSTRAN/faster-whisper · CTranslate2 quantization
  https://opennmt.net/CTranslate2/quantization.html · ONNX Runtime quantization
  https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html · whisper.cpp
  https://github.com/ggml-org/whisper.cpp · vLLM quantization https://docs.vllm.ai/en/latest/features/quantization/
  · PyTorch quantization (migration to torchao) https://docs.pytorch.org/docs/main/quantization.html

## Vietnamese corner
- **Measure on Vietnamese, always.** A Vietnamese row is where quantization error shows first: tones
  are carried by small acoustic differences, and a multilingual tokenizer spends several byte-level
  tokens per syllable, so one flipped token can corrupt a diacritic and cost a whole syllable.
- **Use CER next to WER.** A tone error is one syllable error in WER but one character in CER; if
  WER moves and CER barely does, quantization is hitting diacritics.
- **Long outputs.** Vietnamese transcripts are long in tokens, so decoder cost (and KV-cache size)
  is a larger share of runtime than for English: weight-only quantization of the decoder and shallow
  decoders (turbo) pay off more.
- **Report per dialect** if your evaluation set has region metadata; a quantized model can be fine on
  Northern read speech and worse on Southern spontaneous speech.

← [Lecture 12](../12_finetuning_vi/README.md) · [Course index](../README.md) · [Lecture 14](../14_serving/README.md) →
