# Lecture 08 · Speech-LLMs: encoder + adapter + LLM decoder

> **Level** intermediate · **Time** ~3 h (reading + lab) ·
> **Prerequisites** Lecture 04 (AED & Whisper), Lecture 06 (decoding, LMs, biasing), Lecture 07 (SSL encoders) ·
> **Runtime** GPU (T4 is enough) · _Last updated: 2026-12-18 23:40 (GMT+7)_

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/08_speech_llm.ipynb)

**Code:** [`backends/engines.py`](../../src/modern_asr/backends/engines.py) (`remote` backend),
[`backends/base.py`](../../src/modern_asr/backends/base.py),
[`configs/models.yaml`](../../src/modern_asr/configs/models.yaml) ·
**Lab:** [`notebooks/py/08_speech_llm.py`](../../notebooks/py/08_speech_llm.py)

## Learning objectives
- **Draw** the speech-LLM recipe (audio encoder → adapter → pretrained LLM) and **compute** how many
  audio tokens per second the LLM consumes for a given encoder and downsampling factor.
- **Explain** where speech-LLMs gain accuracy over CTC/transducer and Whisper-style models (language
  priors, context prompts, multilingual decoding) and where they pay for it (latency, compute,
  hallucination, timestamps).
- **Run** Qwen3-ASR through Hugging Face `transformers`, and **measure** WER/CER/RTFx against Whisper
  on the same audio with the same normalizer.
- **Use** a context prompt (glossary) and **measure** both its benefit and its side effects.
- **Serve** a speech-LLM behind vLLM's OpenAI-compatible API and call it through the repo's `remote`
  backend.

## 1. Motivation
Whisper (Lecture 04) showed that an attention encoder-decoder trained on enough weakly labeled audio
transcribes robustly. Its decoder, though, is a small language model trained only on transcripts.
Meanwhile text LLMs learned far more about language, names, numbers and world knowledge from text
alone. A **speech-LLM** connects the two: keep a strong audio encoder, keep a pretrained text LLM, and
train a small **adapter** that turns audio frames into "tokens" the LLM can read.

By late 2026 this family holds most of the top spots on public English leaderboards (see
[docs/landscape-2026.md](../../docs/landscape-2026.md); check the Open ASR Leaderboard directly, it
moves monthly), and the open models are small enough (0.6-3B) to run on one GPU. They are not free:
an autoregressive LLM is slower per second of audio than a CTC or transducer model, and it can
produce fluent text that nobody said. This lecture is about both sides.

## 2. The recipe

```mermaid
flowchart LR
    A[16 kHz audio] --> F[log-mel features<br/>10 ms hop]
    F --> E[audio encoder<br/>Whisper-style / Conformer]
    E --> D[adapter<br/>downsample + project]
    D --> L[pretrained text LLM]
    P[text prompt<br/>system: context / glossary<br/>task: transcribe, language] --> L
    L --> T[transcript tokens<br/>autoregressive]
```

1. **Audio encoder.** Often initialized from a Whisper encoder or a Conformer pre-trained with SSL
   (Lecture 07). It outputs frames at the encoder's rate, e.g. 50 Hz for Whisper (1,500 frames per 30 s).
2. **Adapter.** Downsamples in time (stacking, strided convolution, pooling or a Q-Former-style
   query module) and projects to the LLM's embedding width. This sets the **token rate**.
3. **LLM.** A decoder-only text model. The audio embeddings are inserted into the prompt at
   placeholder positions, followed by an instruction; the LLM generates the transcript.

Training typically proceeds in stages: first align the adapter (and sometimes the encoder) on
ASR data with the LLM frozen, then fine-tune more broadly on ASR and other speech tasks, sometimes
with LoRA on the LLM to keep its text abilities. The details differ per model and are often only
partially published.

### 2.1 Token rate
Prefill cost and context length grow with the number of audio tokens, so the adapter's downsampling
is a key design choice:

| model | encoder rate | adapter | audio tokens into the LLM | source |
|---|---|---|---|---|
| Whisper (AED, for comparison) | 50 Hz | none (cross-attention) | 1,500 per 30 s window | Whisper paper |
| Voxtral Mini / Small | 50 Hz (Whisper large-v3-based encoder) | 4× downsampling | 12.5 Hz | Voxtral paper |
| Qwen3-ASR-0.6B | 100 Hz mel frames | three stride-2 convolutions per 1 s chunk | 13 per second | `processing_qwen3_asr.py` in Transformers; measured in the lab |

The transcript itself is usually shorter in tokens than the audio (the lab prints both rates for a
few FLEURS-vi utterances). So a speech-LLM reads ~13 tokens per second of audio in one parallel
**prefill** pass, then generates the transcript tokens one LLM forward pass each, in the sequential
**decode** loop.

### 2.2 The prompt
Speech-LLMs are chat models. For Qwen3-ASR the Transformers processor builds this prompt (printed in
the lab; audio placeholders are expanded to one `<|audio_pad|>` per audio token):

```text
<|im_start|>system
{optional context, e.g. a glossary}<|im_end|>
<|im_start|>user
<|audio_start|><|audio_pad|>…<|audio_end|><|im_end|>
<|im_start|>assistant
language Vietnamese<asr_text>
```

Without a forced language, the model writes `language <Name><asr_text>` itself, i.e. it performs
language identification as part of decoding. Forcing the language prefills that part, so the model
only generates the transcript.

## 3. Open speech-LLMs in 2026
Facts below are from model cards, papers and release posts (dates as listed in
[docs/landscape-2026.md](../../docs/landscape-2026.md)); none were re-measured here unless stated.

| model | released | size | notes (per card / paper) |
|---|---|---|---|
| Qwen3-ASR 0.6B / 1.7B (+ ForcedAligner 0.6B) | 2026-01 | 0.6B / 1.7B | built on Qwen3-Omni; 30 languages incl. Vietnamese plus 22 Chinese dialects; streaming and offline in one model (streaming via the vLLM backend); Apache-2.0; native Transformers support since 2026-06 (`-hf` checkpoints, Transformers ≥ 5.13) |
| IBM Granite Speech 4.1 2B (+ Plus, + NAR) | 2026-04 | 2B | Apache-2.0; Plus adds speaker attribution and word timestamps, NAR is a non-autoregressive editing variant. The earlier Granite-speech paper describes a Conformer encoder, a windowed query-transformer adapter and LoRA on a Granite LLM |
| Mistral Voxtral Mini 3B (2025-07), Mini 4B Realtime (2026-02) | 2025-07 / 2026-02 | 3B / 4B | Voxtral paper: Mini built on Ministral 3B, Small on Mistral Small 3.1 24B; 32k context, audio up to 40 minutes; Apache-2.0 |
| NVIDIA Canary-Qwen | see card | | SALM: a Canary speech encoder combined with a Qwen LLM |
| Microsoft VibeVoice-ASR (Streaming) | 2026-09 | 1.5B / 7B | long-form, speaker-attributed, timestamps |
| Cohere Transcribe 03-2026 / Transcribe 2 | 2026-03 | 2B (+ 450M Nano) | an **AED**, not a speech-LLM, but it competes with them on the same leaderboards; Apache-2.0 |

From the Qwen3-ASR-0.6B-hf model card (Open ASR Leaderboard numbers as of 2026-06-26): mean WER
6.31, LibriSpeech test-clean 1.69, test-other 3.97. The card gives no Vietnamese WER, which is why
the lab measures it (on 20 utterances only: a smoke test, not a benchmark). Its config
(`config.json` of `Qwen/Qwen3-ASR-0.6B-hf`) lists an 18-layer audio encoder (width 896, 128 mel bins)
and a 28-layer LLM (hidden size 1024); the card lists 0.8B parameters in total. Note that the
Qwen3-ForcedAligner (timestamps) supports 11 languages, and Vietnamese is not one of them per the
Qwen3-ASR README.

## 4. Why speech-LLMs win on accuracy
- **Language priors.** The LLM has read far more text than any ASR corpus contains. Ambiguous audio
  resolves toward plausible text: names, numbers, grammar, punctuation. (This is shallow fusion from
  Lecture 06 taken to its limit: the LM *is* the decoder.)
- **Context as text.** Domain terms, speaker names, the previous turn of a conversation can be put
  in the prompt. No retraining, no n-gram build, no hotword trie.
- **One model, many tasks.** Language ID, transcription, translation and sometimes speaker
  attribution or timestamps share one decoder.
- **Scale transfer.** Improvements in open LLMs can be inherited by swapping or upgrading the LLM.

## 5. What they cost

### 5.1 Compute and latency
A rough rule for transformer inference is ~2 FLOPs per parameter per token. For a speech-LLM:

$$\text{FLOPs} \approx 2 N_\text{enc} \cdot (\text{encoder frames}) + 2 N_\text{LLM} \cdot (\text{audio tokens} + \text{prompt tokens} + \text{output tokens}).$$

The prefill part is parallel and efficient on a GPU. The output tokens are generated one at a time;
at batch 1 each step is dominated by reading the LLM weights from memory, so decode speed is bounded
by memory bandwidth, not FLOPs. A CTC model, by contrast, needs one encoder pass and an argmax
(Lecture 02), and a TDT transducer skips most frames (Lecture 05). Hence the typical picture:
speech-LLMs top accuracy tables, CTC/TDT models top RTFx tables. Serving engines close part of the
gap with **continuous batching**: many requests share each decode step, so throughput scales much
better than batch-1 latency suggests (§7).

### 5.2 Hallucination and other failure modes
- **Fluent text from non-speech.** Noise, music or silence can produce plausible sentences that
  nobody said; Koenecke et al. (2024) documented such hallucinated content in Whisper transcripts,
  often during pauses. The lab feeds noise and silence to each model. Put a VAD in front
  (Lecture 10).
- **Repetition loops.** The decoder can get stuck repeating a token or phrase until
  `max_new_tokens`. Qwen3-ASR's Transformers processor even applies a repetition clean-up heuristic
  when it parses outputs (ported from the original package). Always cap `max_new_tokens` relative to
  the audio length.
- **Over-correction.** A strong prior "fixes" rare words into common ones; the prompt or biasing
  counteracts it (§6).
- **Wrong language.** With automatic language ID, code-switched or accented speech can be
  transcribed (or translated) into the wrong language. Force the language when you know it.
- **Timestamps** are not a by-product of next-token prediction. They come from a separate forced
  aligner (Qwen3-ForcedAligner), a CTC head, or a dedicated model variant (Granite Speech Plus).

## 6. Context prompting
The processor's `prompt=` (Transformers) or `context=` (`qwen-asr` package) puts text in the system
turn. The Qwen3-ASR-0.6B-hf card shows it used for a vocabulary hint
(`"Vocabulary: Quilter, apostle, gospel."`). How to use it well:
- Put **terms that are likely and hard**: names, product codes, jargon. Common words gain nothing.
- Write them in the **output form** you want scored (diacritics, casing, spacing).
- Measure **term recall** on audio that contains the terms and **false insertions** on audio that does
  not. A prompt is soft biasing (Lecture 06 §6.3): it can be ignored, and it can leak.
- Prompt length adds prefill cost to every request; keep glossaries short and relevant per request.

The lab compares no prompt, an **oracle** glossary (the words the model missed: an upper bound you
never have in practice) and a **distractor** glossary (irrelevant medical terms) on FLEURS-vi, and
reports WER, CER, recall of the oracle words and how many distractor words appear in the output.

## 7. Serving with vLLM
vLLM (Kwon et al., 2023) provides paged KV-cache memory management and continuous batching, and
exposes an OpenAI-compatible server. For transcription it serves `POST /v1/audio/transcriptions`
for supported audio models. The Qwen3-ASR README documents two ways to start it:

```bash
pip install -U "qwen-asr[vllm]"      # pins a vLLM version; or install vLLM per its docs
qwen-asr-serve Qwen/Qwen3-ASR-0.6B --gpu-memory-utilization 0.8 --host 0.0.0.0 --port 8001
# or: vllm serve Qwen/Qwen3-ASR-0.6B --port 8001
```

The repo's registry already points at it:

```yaml
# src/modern_asr/configs/models.yaml
qwen3-asr-0.6b:
  backend: remote
  model_id: Qwen/Qwen3-ASR-0.6B
  options: {base_url: "http://127.0.0.1:8001/v1"}
```

### Code walkthrough: the `remote` backend
```python
# src/modern_asr/backends/engines.py
    def _run(self, audio: np.ndarray, language: str | None) -> Transcript:
        headers = {}
        key_env = self.options.get("api_key_env")
        if key_env and os.environ.get(key_env):
            headers["Authorization"] = f"Bearer {os.environ[key_env]}"
        data = {"model": self.model_id, "response_format": "json"}
        if language:
            data["language"] = language
        r = self.client.post(
            f"{self.base_url}/audio/transcriptions",
            headers=headers,
            data=data,
            files={"file": ("audio.wav", to_wav_bytes(audio, self.sample_rate), "audio/wav")},
        )
        r.raise_for_status()
        return Transcript(text=r.json()["text"].strip(), language=language)
```

- The audio is sent as a 16 kHz WAV file in a multipart form, the same request an OpenAI client sends,
  so the backend works with vLLM, the repo's own `masr serve` (Lecture 14) and hosted APIs.
- The API key is read at call time from an environment variable whose **name** is in the config;
  keys never live in YAML, code or logs.
- `BaseTranscriber.transcribe` wraps `_run` with timing, so RTFx through HTTP is measured exactly
  like in-process RTFx (it includes network and queueing time, which is what a client experiences).

Then benchmark it like any other model:
```bash
masr bench -m qwen3-asr-0.6b -d fleurs-vi --limit 200
masr bench -m whisper-large-v3-turbo -d fleurs-vi --limit 200
```
`masr bench` sends one request at a time. To see what continuous batching buys, send requests
concurrently (exercise 2).

## 8. Lab
Notebook: [`notebooks/08_speech_llm.ipynb`](../../notebooks/08_speech_llm.ipynb). GPU (Colab T4 is
enough); downloads ~1.6 GB (`Qwen/Qwen3-ASR-0.6B-hf`) and ~0.2 GB (Whisper tiny + base), plus 20
FLEURS-vi and 20 LibriSpeech utterances streamed from the Hub. On CPU it runs with 4 utterances per
set.

1. **Adapter class.** `Qwen3ASRTransformers(BaseTranscriber)` wraps `AutoProcessor` +
   `AutoModelForMultimodalLM` (`apply_transcription_request` → `generate` →
   `decode(return_format="transcription_only")`), so it plugs into the same scoring code as every
   backend. If the installed Transformers is too old, the notebook says so and the Whisper parts still
   run (on Colab it upgrades Transformers first).
2. **Anatomy.** Parameters per module (LLM vs audio encoder vs projector), config sizes, audio tokens
   per second vs transcript tokens per second, and the literal prompt.
3. **Accuracy and speed.** WER / CER / RTFx at batch 1 for `whisper-tiny`, `whisper-base`
   (`load_backend`) and Qwen3-ASR-0.6B on FLEURS-vi and LibriSpeech test-clean, plus side-by-side
   outputs.
4. **Context prompting.** None / oracle glossary / distractor glossary on FLEURS-vi.
5. **Hallucination probe.** 8 s of white noise and of silence through every model.
6. **Official `qwen-asr` package** (opt-in cell; it pins `transformers==4.57.6` in its
   `pyproject.toml` at the time of writing, so use a separate environment).
7. **Serving** with vLLM and the `remote` backend (shown, not run).

Expected outputs: about 13 audio tokens per second; Qwen3-ASR far more accurate than Whisper
tiny/base on Vietnamese (this repo measured whisper-tiny at 72% WER on 20 FLEURS-vi utterances, CPU);
exact WER and RTFx vary with GPU, dtype and the 20 utterances.

## 9. Common pitfalls
- **Comparing at different batch sizes or precisions.** RTFx at batch 1 in fp32 and throughput under
  vLLM with continuous batching in bf16 are different measurements. State batch size, dtype and GPU.
- **Not forcing the language.** Automatic language ID is a source of errors on short or
  code-switched utterances; for a known-language benchmark, force it (`language="vi"`).
- **Scoring raw outputs.** Speech-LLMs write punctuation, casing and digits. Normalize both sides
  (`normalize_vi`, `normalize_en`); decide written vs spoken numbers (Lecture 11).
- **Unbounded generation.** Without a sensible `max_new_tokens`, a repetition loop costs seconds of
  GPU time and returns garbage. Bound it by audio duration.
- **Batched `generate` with right padding.** Decoder-only generation needs left padding (or
  per-request batching as vLLM does). The lab uses batch 1; check the tokenizer's `padding_side`
  before batching prompts yourself.
- **bf16 on a T4.** The T4 has no fast bf16; the lab uses fp32 there (0.8B parameters fit easily).
  fp16 can overflow in some LLM layers; test before relying on it.
- **Installing a package that pins Transformers.** `qwen-asr` pins an older Transformers; installing
  it into your main environment silently downgrades everything else. Use a separate environment.
- **Treating a prompt as a guarantee.** Prompted terms can be ignored or inserted where they were
  not spoken. Measure both.

## 10. Exercises
1. ★ Run the context experiment with a *realistic* glossary: 20 rare words or names you choose from
   the FLEURS-vi references *before* looking at model errors. Report WER, term recall and false
   insertions.
2. ★★ Serve Qwen3-ASR-0.6B with vLLM and send 64 FLEURS-vi requests concurrently (thread pool around
   `load_backend("qwen3-asr-0.6b").transcribe`). Compare total audio seconds per wall-clock second with
   the batch-1 RTFx from the notebook.
   <details><summary>Hint</summary>Measure wall time around the whole pool, not the sum of
   per-request <code>compute_seconds</code>: under batching, per-request latency goes up while total
   throughput goes up much more.</details>
3. ★★ Automatic vs forced language: transcribe the FLEURS-vi and LibriSpeech sets with
   `language=None` and parse the detected language with `processor.decode(..., return_format="parsed")`.
   How often is it wrong, and what happens to WER?
4. ★★ Hallucination stress test: mix FLEURS-vi utterances with music or babble at 0, 5, 10 dB SNR and
   compare insertion rates of Whisper and Qwen3-ASR. Then put the repo's `EnergyVAD` in front.
5. ★★★ Replace the 0.6B model with `Qwen/Qwen3-ASR-1.7B-hf` (more download and memory). Plot WER vs
   RTFx for all four models on 100 utterances per set.
6. ★★★ Compare with a CTC model fine-tuned in Lecture 07 plus the n-gram LM and hotwords of
   Lecture 06 on a domain of your choice: where does each approach win?

## 11. Check your understanding
1. What are the three components of a speech-LLM, and which one sets the audio token rate?
2. Qwen3-ASR feeds ~13 audio tokens per second into its LLM. Roughly how many audio tokens does a
   20-second utterance cost, and in which phase (prefill or decode) are they processed?
3. Why is a speech-LLM's batch-1 RTFx usually much lower than a CTC model's, and what recovers
   throughput in serving?
4. Name two failure modes of speech-LLMs that CTC models do not have in the same form.
5. What does forcing the language do in Qwen3-ASR's prompt?
6. Why does the lab report distractor-word insertions next to WER for context prompting?

<details><summary>Answers</summary>

1. Audio encoder, adapter (downsample + project), text LLM. The adapter's downsampling (with the
   encoder's frame rate) sets the token rate.
2. About 260 tokens, processed in parallel in the prefill pass; only the transcript tokens are
   generated in the sequential decode loop.
3. Every output token needs a full LLM forward pass, sequentially, and at batch 1 that is
   memory-bandwidth bound; a CTC model needs one encoder pass. Continuous batching (vLLM) shares each
   decode step across many requests.
4. Fluent hallucinations on non-speech, repetition loops, over-correction toward common words,
   wrong-language output (CTC models can output garbage on noise, but they cannot invent long
   fluent sentences).
5. It prefills the assistant turn with `language <Name><asr_text>`, so the model skips language
   identification and generates only the transcript in that language.
6. A prompt is soft biasing: it can raise recall of listed terms and also make the model write them
   where they were not spoken. WER alone can hide that trade-off.

</details>

## 12. Further reading
- ⭐ Shi, X., Wang, X., Guo, Z., et al. (Qwen Team) (2026). *Qwen3-ASR Technical Report*. [arXiv:2601.21337](https://arxiv.org/abs/2601.21337) ·
  [code](https://github.com/QwenLM/Qwen3-ASR) · [model card](https://huggingface.co/Qwen/Qwen3-ASR-0.6B-hf).
- ⭐ Liu, A. H., Ehrenberg, A., Lo, A., et al. (Mistral AI) (2025). *Voxtral*. [arXiv:2507.13264](https://arxiv.org/abs/2507.13264).
- Saon, G., et al. (2025). *Granite-speech: open-source speech-aware LLMs with strong English ASR
  capabilities*. [arXiv:2505.08699](https://arxiv.org/abs/2505.08699).
- Tang, C., et al. (2023). *SALMONN: Towards Generic Hearing Abilities for Large Language Models*.
  [arXiv:2310.13289](https://arxiv.org/abs/2310.13289).
- Chu, Y., et al. (2023). *Qwen-Audio: Advancing Universal Audio Understanding via Unified
  Large-Scale Audio-Language Models*. [arXiv:2311.07919](https://arxiv.org/abs/2311.07919).
- Radford, A., et al. (2022). *Robust Speech Recognition via Large-Scale Weak Supervision*.
  [arXiv:2212.04356](https://arxiv.org/abs/2212.04356). Whisper.
- Kwon, W., et al. (2023). *Efficient Memory Management for Large Language Model Serving with
  PagedAttention*. SOSP 2023. [arXiv:2309.06180](https://arxiv.org/abs/2309.06180). vLLM.
- Koenecke, A., Choi, A. S. G., Mei, K. X., Schellmann, H., Sloane, M. (2024). *Careless Whisper:
  Speech-to-Text Hallucination Harms*. FAccT 2024. [arXiv:2402.08021](https://arxiv.org/abs/2402.08021).
- Srivastav, V., Zheng, S., Bezzam, E., et al. (2025). *Open ASR Leaderboard: Towards Reproducible
  and Transparent Multilingual and Long-Form Speech Recognition Evaluation*. [arXiv:2510.06961](https://arxiv.org/abs/2510.06961).
- Model landscape and sources for the 2026 releases: [docs/landscape-2026.md](../../docs/landscape-2026.md).

## Vietnamese corner
- **Vietnamese is supported, but measure it.** Qwen3-ASR lists Vietnamese among its 30 languages;
  model cards rarely report Vietnamese WER, so run `masr bench -d fleurs-vi` (and your own domain
  data) before choosing. FLEURS is read Wikipedia text; conversational and dialectal speech is harder.
- **Normalization matters even more with LLM decoders.** They output punctuation, casing, digits
  ("15/3", "2,5 triệu") and either tone-placement style. Score with `normalize_vi` on both sides and
  decide how numbers are written (Lecture 11).
- **Context prompts in Vietnamese.** Write glossary terms with full diacritics in NFC, as they
  should appear in the output ("Nguyễn Thị Minh Khai", "VinFast"). Code-switched English terms are
  good candidates for the prompt.
- **Timestamps.** Qwen3-ForcedAligner does not list Vietnamese (README), so for Vietnamese word
  timestamps use CTC forced alignment with a Vietnamese CTC model (Lectures 07 and 10).
- **Compare against a VI-specialized baseline**: PhoWhisper (`phowhisper-large` in the registry) or a
  fine-tuned CTC model, not only against multilingual Whisper.

← [Lecture 07](../07_ssl/README.md) · [Course index](../README.md) · [Lecture 09](../09_streaming/README.md) →
