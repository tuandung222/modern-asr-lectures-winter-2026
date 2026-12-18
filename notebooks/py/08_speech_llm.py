# colab: gpu
# %% [markdown]
# # Lecture 08 · Speech-LLMs: lab
# We open up a 2026 speech-LLM, **Qwen3-ASR-0.6B**, and compare it with Whisper on the same
# audio:
# 1. anatomy: audio encoder → projector → LLM, and how many *audio tokens per second* the LLM sees;
# 2. WER / CER / RTFx on ~20 FLEURS-vi and ~20 LibriSpeech utterances vs `whisper-tiny` and
#    `whisper-base` (batch 1, same GPU, same normalizer);
# 3. **context prompting**: give the model a glossary in the system prompt; what helps, what hurts;
# 4. a hallucination probe on noise and silence;
# 5. how to serve it with vLLM and call it through the repo's `remote` backend (shown, not run).
#
# Qwen3-ASR runs here through the **native Transformers integration** (`Qwen3ASRForConditionalGeneration`,
# checkpoint `Qwen/Qwen3-ASR-0.6B-hf`, Transformers ≥ 5.13 per the model card). The official
# `qwen-asr` package is shown in §6: it pins its own Transformers version, so install it in a
# separate environment. Downloads: ~1.6 GB (Qwen3-ASR-0.6B-hf) + ~0.2 GB (Whisper tiny + base).
#
# [Lecture text](https://github.com/tuandung222/modern-asr-lectures-winter-2026/blob/main/course/08_speech_llm/README.md)

# %% [markdown]
# ## 0. Setup

# %%
import importlib.util
import subprocess
import sys

# fmt: off
if importlib.util.find_spec("modern_asr") is None:  # Colab: install the course package (+ extras)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "modern-asr[hf] @ git+https://github.com/tuandung222/modern-asr-lectures-winter-2026"],
                   check=True)
# fmt: on
# Qwen3-ASR is native in Transformers >= 5.13 (model card). Upgrade only on Colab, before
# transformers is imported; elsewhere we never touch an existing environment (§1 prints a message).
from importlib.metadata import version

try:
    IN_COLAB = importlib.util.find_spec("google.colab") is not None
except ModuleNotFoundError:
    IN_COLAB = False
tf_version = tuple(int(x) for x in version("transformers").split(".")[:2])
if IN_COLAB and tf_version < (5, 13):
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=5.13"], check=True
    )

# %%
import time

import numpy as np
import torch
import transformers

from modern_asr.backends.base import BaseTranscriber, Transcript
from modern_asr.bench.runner import iter_dataset
from modern_asr.metrics import char_counts, word_counts
from modern_asr.registry import datasets, load_backend
from modern_asr.text import normalize

device = "cuda" if torch.cuda.is_available() else "cpu"
ON_GPU = device == "cuda"
N_PER_SET = 20 if ON_GPU else 4  # utterances per dataset (CPU: a smoke run)
QWEN_ID = "Qwen/Qwen3-ASR-0.6B-hf"
print(f"device={device}  transformers={transformers.__version__}  utts/set={N_PER_SET}")

t0 = time.perf_counter()
SETS = {
    "fleurs-vi": ("vi", list(iter_dataset(datasets()["fleurs-vi"], limit=N_PER_SET))),
    "librispeech-test-clean": (
        "en",
        list(iter_dataset(datasets()["librispeech-test-clean"], limit=N_PER_SET)),
    ),
}
for name, (_, utts) in SETS.items():
    print(f"{name:24} {len(utts)} utts, {sum(u.audio.size for u in utts) / 16000:.0f} s audio")
print(f"loaded in {time.perf_counter() - t0:.0f} s")

# %% [markdown]
# ## 1. A thin adapter: Qwen3-ASR as a `Transcriber`
# Everything in this repo talks to one interface (`transcribe(audio_16k, language=...) ->
# Transcript`). Wrapping the model in `BaseTranscriber` gives us timing (RTFx) for free and lets us
# reuse the same scoring code for every model. The processor's `apply_transcription_request` builds
# the chat prompt: an optional **system prompt** (context), the audio, and an assistant turn
# pre-filled with `language <Name><asr_text>` when we force the language.


# %%
class Qwen3ASRTransformers(BaseTranscriber):
    name = "qwen3-asr-transformers"

    def __init__(
        self, model_id: str = QWEN_ID, prompt: str | None = None, max_new_tokens: int = 256
    ):
        super().__init__(model_id)
        from transformers import AutoModelForMultimodalLM, AutoProcessor

        bf16 = ON_GPU and torch.cuda.is_bf16_supported()
        dtype = (
            torch.bfloat16 if bf16 else torch.float32
        )  # T4 has no fast bf16: use fp32 (0.8B fits)
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = (
            AutoModelForMultimodalLM.from_pretrained(model_id, dtype=dtype).to(device).eval()
        )
        self.prompt, self.max_new_tokens = prompt, max_new_tokens

    def inputs(self, audio: np.ndarray, language: str | None, prompt: str | None = None):
        return self.processor.apply_transcription_request(
            audio=audio, language=language, prompt=prompt if prompt is not None else self.prompt
        ).to(self.model.device, self.model.dtype)

    def _run(self, audio: np.ndarray, language: str | None) -> Transcript:
        inputs = self.inputs(audio, language)
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        new_tokens = out[:, inputs["input_ids"].shape[1] :]
        text = self.processor.decode(new_tokens, return_format="transcription_only")[0]
        return Transcript(text=text.strip(), language=language)


qwen = None
try:
    t0 = time.perf_counter()
    qwen = Qwen3ASRTransformers()
    print(f"loaded {QWEN_ID} in {time.perf_counter() - t0:.0f} s, dtype {qwen.model.dtype}")
except Exception as e:  # old transformers, no network, gated download...
    print(
        f"Could not load {QWEN_ID} ({type(e).__name__}: {e}).\n"
        "Qwen3-ASR needs transformers>=5.13 (see https://huggingface.co/Qwen/Qwen3-ASR-0.6B-hf).\n"
        "The Whisper parts below still run."
    )

# %% [markdown]
# ## 2. Anatomy: encoder → projector → LLM
# Count parameters per top-level module, read the sizes from the config, and measure the token
# rate: how many audio embeddings the LLM receives per second of speech, compared with how many
# text tokens the transcript needs.

# %%
if qwen is not None:
    from collections import Counter

    groups: Counter = Counter()
    for n, p in qwen.model.named_parameters():
        groups[".".join(n.split(".")[:2])] += p.numel()
    for g, n in groups.most_common():
        print(f"{g:32} {n / 1e6:8.1f} M")
    a_cfg, t_cfg = qwen.model.config.audio_config, qwen.model.config.text_config
    print(
        f"audio encoder: {a_cfg.encoder_layers} layers, d_model {a_cfg.d_model}, {a_cfg.num_mel_bins} mel bins"
    )
    print(
        f"LLM: {t_cfg.num_hidden_layers} layers, hidden {t_cfg.hidden_size}, vocab {t_cfg.vocab_size}"
    )

    lang, utts = SETS["fleurs-vi"]
    proc = qwen.processor
    for u in utts[:3]:
        ids = qwen.inputs(u.audio, lang)["input_ids"][0]
        n_audio = int((ids == proc.audio_token_id).sum())
        n_text = len(proc.tokenizer(normalize(u.text, "vi")).input_ids)
        sec = u.audio.size / 16000
        print(
            f"{sec:5.1f} s audio -> {n_audio:4d} audio tokens ({n_audio / sec:4.1f}/s); "
            f"transcript = {n_text} text tokens ({n_text / sec:4.1f}/s)"
        )
    print("\nThe prompt the LLM actually sees (audio placeholders not yet expanded):")
    print(proc.apply_transcription_request(audio=utts[0].audio, language="vi", tokenize=False)[0])

# %% [markdown]
# **What to notice**
# - Most parameters sit in the LLM (and its large text vocabulary embedding); the audio encoder is
#   the smaller part. The projector is tiny: it only maps encoder frames into the LLM's embedding
#   space.
# - About 13 audio tokens per second go in; compare with the text tokens per second the transcript
#   needs. Prefill (audio + prompt) is processed in one parallel pass; the cost is the autoregressive
#   loop over output tokens, one LLM forward pass each.

# %% [markdown]
# ## 3. Accuracy and speed vs Whisper (batch 1)
# One warm-up call per model (CUDA kernels, caches), then every utterance once. WER and CER after the
# repo's normalizer for each language; RTFx = seconds of audio / seconds of compute.


# %%
def score(asr, name, lang, utts, warmup=True):
    if warmup:
        asr.transcribe(utts[0].audio[:16000], language=lang)
    words = chars = None
    audio_s = compute_s = 0.0
    hyps = []
    for u in utts:
        out = asr.transcribe(u.audio, language=lang)
        hyps.append(out.text)
        norm = lambda t: normalize(t, lang)
        w, c = word_counts(u.text, out.text, norm), char_counts(u.text, out.text, norm)
        words = w if words is None else words + w
        chars = c if chars is None else chars + c
        audio_s += out.audio_seconds
        compute_s += out.compute_seconds
    return {
        "model": name,
        "wer": words.rate,
        "cer": chars.rate,
        "rtfx": audio_s / compute_s,
        "hyps": hyps,
    }


results = []
backends = {"whisper-tiny": "whisper-tiny", "whisper-base": "hf:openai/whisper-base"}
for name, ref in backends.items():
    asr = load_backend(ref)
    for ds, (lang, utts) in SETS.items():
        results.append({"dataset": ds, **score(asr, name, lang, utts)})
    del asr
if qwen is not None:
    for ds, (lang, utts) in SETS.items():
        try:
            results.append({"dataset": ds, **score(qwen, "qwen3-asr-0.6b", lang, utts)})
        except Exception as e:
            print(f"Qwen3-ASR failed on {ds}: {type(e).__name__}: {e}")

print(f"{'dataset':24} {'model':16} {'WER':>7} {'CER':>7} {'RTFx':>7}")
for r in results:
    print(f"{r['dataset']:24} {r['model']:16} {r['wer']:7.1%} {r['cer']:7.1%} {r['rtfx']:7.1f}")

# %%
lang, utts = SETS["fleurs-vi"]
by_model = {r["model"]: r["hyps"] for r in results if r["dataset"] == "fleurs-vi"}
for i in range(min(3, len(utts))):
    print(f"ref            : {normalize(utts[i].text, 'vi')[:100]}")
    for m, hyps in by_model.items():
        print(f"{m:15}: {normalize(hyps[i], 'vi')[:100]}")
    print()

# %% [markdown]
# **What to notice**
# - Expect Qwen3-ASR to be far more accurate than Whisper tiny/base on Vietnamese (Whisper's small
#   checkpoints are weak on Vietnamese; this repo measured whisper-tiny at 72% WER on 20 FLEURS-vi
#   utterances on CPU). Twenty utterances per set is a smoke test, not a benchmark: run
#   `masr bench` on a few hundred before you conclude anything (lecture 11).
# - RTFx at batch 1 hides what servers do: batch many requests. Speech-LLMs benefit a lot from
#   continuous batching in vLLM (§7); Whisper via the HF pipeline at batch 1 is not its best case
#   either. Compare engines at the batch size you will deploy.

# %% [markdown]
# ## 4. Context prompting
# The processor's `prompt=` argument becomes the **system prompt**. The model card shows it used
# for vocabulary hints. We try three prompts on the Vietnamese set:
# - **none**;
# - **oracle glossary**: the reference words the model *missed* without a prompt (an upper bound:
#   in real use you only know your domain terms, not the errors);
# - **distractor glossary**: plausible but irrelevant medical terms, to see whether the model starts
#   writing words that are not in the audio.

# %%
DISTRACTORS = [
    "bệnh viện",
    "kháng sinh",
    "huyết áp",
    "tiểu đường",
    "phẫu thuật",
    "bác sĩ",
    "xét nghiệm",
]


def run_with_prompt(prompt, lang, utts):
    qwen.prompt = prompt
    try:
        return score(qwen, "qwen", lang, utts, warmup=False)
    finally:
        qwen.prompt = None


if qwen is not None and any(r["model"] == "qwen3-asr-0.6b" for r in results):
    lang, utts = SETS["fleurs-vi"]
    base_hyps = next(
        r["hyps"] for r in results if r["model"] == "qwen3-asr-0.6b" and r["dataset"] == "fleurs-vi"
    )
    missed: list[str] = []
    for u, h in zip(utts, base_hyps, strict=True):
        hyp_words = set(normalize(h, "vi").split())
        missed += [
            w for w in normalize(u.text, "vi").split() if w not in hyp_words and w not in missed
        ]
    oracle = missed[:40]
    prompts = {
        "none": None,
        "oracle glossary": "Từ vựng: " + ", ".join(oracle),
        "distractor glossary": "Từ vựng: " + ", ".join(DISTRACTORS),
    }
    print(f"oracle glossary ({len(oracle)} words): {', '.join(oracle[:15])} ...")
    print(
        f"{'prompt':22} {'WER':>7} {'CER':>7} {'oracle-word recall':>19} {'distractor words out':>21}"
    )
    for name, prompt in prompts.items():
        r = run_with_prompt(prompt, lang, utts)
        hyp_norm = [normalize(h, "vi") for h in r["hyps"]]
        ref_norm = [normalize(u.text, "vi") for u in utts]
        found = sum(
            w in h.split()
            for ref, h in zip(ref_norm, hyp_norm, strict=True)
            for w in ref.split()
            if w in oracle
        )
        total = sum(w in oracle for ref in ref_norm for w in ref.split())
        leaked = sum(h.count(d) for h in hyp_norm for d in DISTRACTORS) - sum(
            ref.count(d) for ref in ref_norm for d in DISTRACTORS
        )
        print(
            f"{name:22} {r['wer']:7.1%} {r['cer']:7.1%} {found / max(total, 1):19.0%} {leaked:21d}"
        )
else:
    print("Qwen3-ASR not available: skipping the context experiment.")

# %% [markdown]
# **What to notice**
# - The oracle glossary is the most a prompt can possibly give; if it barely helps, the errors are
#   acoustic, not lexical. Real glossaries (product names, people, codes) help most on exactly the
#   rare words that an LLM prior would otherwise "correct" into common ones.
# - Watch the last column. A useful prompt changes recall of the listed terms without the model
#   writing them where nobody said them. Measure both, as in the hotword lab of lecture 06.
# - A longer prompt is more prefill work per request: cheap, but not free.

# %% [markdown]
# ## 5. Hallucination probe: noise and silence
# Autoregressive decoders with a strong language prior can produce fluent text from no speech.
# Feed 8 s of white noise and 8 s of digital silence to each model.

# %%
probe_rng = np.random.default_rng(0)
probes = {
    "white noise": (0.05 * probe_rng.standard_normal(8 * 16000)).astype(np.float32),
    "silence": np.zeros(8 * 16000, dtype=np.float32),
}
models = {name: load_backend(ref) for name, ref in backends.items()}
if qwen is not None:
    models["qwen3-asr-0.6b"] = qwen
for pname, audio in probes.items():
    for mname, asr in models.items():
        for lang in ("vi", "en"):
            try:
                text = asr.transcribe(audio, language=lang).text
            except Exception as e:
                text = f"<error {type(e).__name__}>"
            print(f"{pname:12} {mname:15} lang={lang}: {text[:80]!r}")
del models

# %% [markdown]
# **What to notice:** an empty string is the right answer. Anything else is a hallucination that a
# VAD in front of the model (lecture 10) or a no-speech check should catch. The exact outputs vary
# by model version and language; the point is to *test* your model on non-speech before shipping.

# %% [markdown]
# ## 6. The official `qwen-asr` package (optional, separate environment)
# The Qwen team's package wraps the same model with batching, long-audio handling and the
# Qwen3-ForcedAligner for timestamps. At the time of writing its `pyproject.toml` pins
# `transformers==4.57.6`, which would downgrade the Transformers 5.x used by the rest of the
# course, so install it in its own environment / Colab runtime:
# ```bash
# pip install -U qwen-asr            # transformers backend; the [vllm] extra adds vLLM
# ```
# ```python
# import torch
# from qwen_asr import Qwen3ASRModel
#
# asr = Qwen3ASRModel.from_pretrained(
#     "Qwen/Qwen3-ASR-0.6B",            # note: the original checkpoint, not the -hf one
#     dtype=torch.bfloat16, device_map="cuda:0",
#     max_inference_batch_size=32, max_new_tokens=256,
# )
# results = asr.transcribe(
#     audio=[(wav_16k, 16000), "path/or/url.wav"],   # (np.ndarray, sr), path, URL or base64
#     language=["Vietnamese", None],                 # None = automatic language identification
#     context=["Từ vựng: Vingroup, VinFast", ""],    # optional context per item
# )
# print(results[0].language, results[0].text)
# ```
# The cell below runs it only if the package is already importable *and* you opt in.

# %%
RUN_QWEN_ASR_PACKAGE = False  # set True in an environment where `pip install qwen-asr` was done
if RUN_QWEN_ASR_PACKAGE and importlib.util.find_spec("qwen_asr") is not None:
    try:
        from qwen_asr import Qwen3ASRModel

        pkg = Qwen3ASRModel.from_pretrained(
            "Qwen/Qwen3-ASR-0.6B",
            dtype=torch.bfloat16 if ON_GPU else torch.float32,
            device_map="cuda:0" if ON_GPU else "cpu",
            max_inference_batch_size=8,
            max_new_tokens=256,
        )
        lang, utts = SETS["fleurs-vi"]
        res = pkg.transcribe(audio=[(u.audio, 16000) for u in utts[:4]], language="Vietnamese")
        for u, r in zip(utts[:4], res, strict=True):
            print(f"ref: {normalize(u.text, 'vi')[:70]}\nhyp: {normalize(r.text, 'vi')[:70]}\n")
    except Exception as e:
        print(
            f"qwen-asr package call failed ({type(e).__name__}: {e}); see https://github.com/QwenLM/Qwen3-ASR"
        )
else:
    print("skipped: qwen-asr package not requested / not installed (see the markdown above)")

# %% [markdown]
# ## 7. Serving with vLLM, calling through the `remote` backend (not executed)
# For throughput you serve the model behind an OpenAI-compatible endpoint and keep the client
# simple. The Qwen3-ASR README documents both `vllm serve` and its `qwen-asr-serve` wrapper; the
# registry entries `qwen3-asr-0.6b` / `qwen3-asr-1.7b` expect the server on port 8001.
# ```bash
# # terminal 1 (GPU box): check the Qwen3-ASR README / vLLM docs for the versions they pin
# pip install -U "qwen-asr[vllm]"
# qwen-asr-serve Qwen/Qwen3-ASR-0.6B --gpu-memory-utilization 0.8 --host 0.0.0.0 --port 8001
# #   or: vllm serve Qwen/Qwen3-ASR-0.6B --port 8001
#
# # terminal 2: the same benchmark as above, now through HTTP
# masr bench -m qwen3-asr-0.6b -d fleurs-vi --limit 200
# masr bench -m whisper-large-v3-turbo -d fleurs-vi --limit 200
# ```
# ```python
# from modern_asr.registry import load_backend
#
# asr = load_backend("qwen3-asr-0.6b")                     # backend "remote", base_url :8001/v1
# # or any server: load_backend("remote:Qwen/Qwen3-ASR-0.6B", base_url="http://gpu-box:8001/v1")
# print(asr.transcribe(audio_16k, language="vi").text)     # POST /v1/audio/transcriptions
# ```
# The `remote` backend sends a WAV file and `language` as multipart form data and reads `text`
# from the JSON reply; an API key, if the server needs one, is read from the environment variable
# named by `api_key_env` at call time. To measure what batching buys, send requests concurrently
# (e.g. a thread pool) and compare total audio seconds per wall-clock second with the batch-1
# numbers from §3.

# %% [markdown]
# ## Exercises
# See the [lecture](https://github.com/tuandung222/modern-asr-lectures-winter-2026/blob/main/course/08_speech_llm/README.md#exercises):
# term recall with a real glossary, batch-1 vs batched throughput, automatic language ID vs forced
# language, and the 1.7B model.
