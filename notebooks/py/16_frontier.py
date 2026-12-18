# %% [markdown]
# # Lecture 16 · Frontier: lab "why non-autoregressive?"
#
# Most 2026 frontier work on ASR decoding (transcript editing, masked diffusion, Granite Speech 4.1
# NAR) starts from one observation: an autoregressive (AR) decoder needs **one sequential forward pass
# per output token**, while a CTC model needs **one forward pass per utterance**. This lab measures
# that observation instead of taking it on faith:
#
# 1. split Whisper's latency into **encoder** time and **per-token decoder** time with a hand-written
#    greedy loop (KV cache on), on real LibriSpeech utterances;
# 2. run a CTC model (`facebook/wav2vec2-base-960h`) on the same audio: WER and latency;
# 3. plot **latency vs transcript length** for AR and CTC, sweep the number of decoder steps, and
#    see what the KV cache buys;
# 4. count sequential passes for AR vs CTC vs iterative (mask-predict / diffusion-style) decoding.
#
# Runs on CPU with `whisper-tiny` (~150 MB) or on GPU with `whisper-base` (~290 MB); wav2vec2-base
# is ~380 MB. A few minutes on a CPU.
#
# [Lecture text](https://github.com/tuandung222/modern-asr-lectures-winter-2026/blob/main/course/16_frontier/README.md)

# %% [markdown]
# ## 0. Setup

# %%
import importlib.util
import subprocess
import sys

if importlib.util.find_spec("modern_asr") is None:  # Colab: install the course package (+ extras)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "modern-asr[hf] @ git+https://github.com/tuandung222/modern-asr-lectures-winter-2026",
        ],
        check=True,
    )

# %%
import inspect
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from modern_asr.bench.runner import iter_dataset
from modern_asr.decoding import greedy_decode
from modern_asr.metrics import word_counts
from modern_asr.registry import datasets
from modern_asr.text import normalize_en

torch.set_num_threads(min(8, os.cpu_count() or 1))
device = "cuda" if torch.cuda.is_available() else "cpu"
WHISPER_ID = "openai/whisper-base" if device == "cuda" else "openai/whisper-tiny"
CTC_ID = "facebook/wav2vec2-base-960h"
OUT = (
    Path("/content")
    if Path("/content").exists()
    else Path(tempfile.mkdtemp(prefix="frontier_lab_"))
)
print("device:", device, "| AR model:", WHISPER_ID, "| CTC model:", CTC_ID, "| outputs:", OUT)


def sync() -> None:
    if device == "cuda":
        torch.cuda.synchronize()


def timed(fn, *args, **kwargs):
    """Run fn and return (result, seconds), with CUDA synchronisation so GPU timings are honest."""
    sync()
    t0 = time.perf_counter()
    out = fn(*args, **kwargs)
    sync()
    return out, time.perf_counter() - t0


# %% [markdown]
# ### Data: 20 LibriSpeech test-clean utterances (≤ 30 s)
#
# The registered mirror is sorted longest-first, so these are long read-speech utterances (about
# 26-30 s, 50-90 words): good for showing decoder cost. Whisper only sees 30 s windows, so we drop
# the few utterances that are longer.

# %%
utts = [
    u
    for u in iter_dataset(datasets()["librispeech-test-clean"], limit=29)
    if u.audio.size <= 30 * 16000
][:20]
print(
    f"{len(utts)} utterances, {sum(u.audio.size for u in utts) / 16000:.0f} s audio, "
    f"{sum(len(u.text.split()) for u in utts)} reference words"
)

# %% [markdown]
# ## 1. Where does Whisper's time go?
#
# `model.generate()` hides the loop. We write greedy decoding ourselves so we can time each piece:
#
# - **encoder**: one forward pass over the log-mel input, which Whisper always pads to 30 s
#   (3000 frames), so its cost does not depend on how much speech there is;
# - **decoder**: one forward pass *per generated token*, each depending on the previous token.
#   The KV cache (`past_key_values`) stores keys/values of earlier tokens, and the cross-attention
#   keys/values of the encoder output, so each step only processes the newest token.

# %%
from transformers import AutoProcessor, WhisperForConditionalGeneration

w_proc = AutoProcessor.from_pretrained(WHISPER_ID)
whisper = WhisperForConditionalGeneration.from_pretrained(WHISPER_ID).to(device).float().eval()
tok = w_proc.tokenizer
PROMPT = tok.convert_tokens_to_ids(
    ["<|startoftranscript|>", "<|en|>", "<|transcribe|>", "<|notimestamps|>"]
)
EOT = tok.convert_tokens_to_ids("<|endoftext|>")
gen_cfg = whisper.generation_config
SUPPRESS = torch.tensor(list(getattr(gen_cfg, "suppress_tokens", None) or []), dtype=torch.long)
BEGIN_SUPPRESS = torch.tensor(
    list(getattr(gen_cfg, "begin_suppress_tokens", None) or []), dtype=torch.long
)
# transformers renamed the KV-cache argument `past_key_values` -> `cache` during 5.x; support both.
CACHE_KW = (
    "cache" if "cache" in inspect.signature(whisper.forward).parameters else "past_key_values"
)
print(
    "KV-cache kwarg:",
    CACHE_KW,
    "| prompt ids",
    PROMPT,
    "| EOT",
    EOT,
    "| suppressed ids:",
    len(SUPPRESS),
)
print(
    f"{sum(p.numel() for p in whisper.model.encoder.parameters()) / 1e6:.1f}M encoder params, "
    f"{sum(p.numel() for p in whisper.model.decoder.parameters()) / 1e6:.1f}M decoder params"
)


@torch.inference_mode()
def whisper_greedy(
    audio: np.ndarray, max_new_tokens: int = 220, ignore_eot: bool = False, use_cache: bool = True
) -> dict:
    """Greedy decoding with per-step timings. ignore_eot=True forces exactly max_new_tokens steps."""
    feats = w_proc.feature_extractor(audio, sampling_rate=16000, return_tensors="pt").input_features
    feats = feats.to(device)
    enc, t_enc = timed(whisper.get_encoder(), feats)
    ids = torch.tensor([PROMPT], device=device)
    past, out_ids, step_s = None, [], []
    cur = ids
    for step in range(max_new_tokens):
        sync()
        t0 = time.perf_counter()
        o = whisper(
            encoder_outputs=enc,
            decoder_input_ids=cur if use_cache else ids,
            use_cache=use_cache,
            **{CACHE_KW: past if use_cache else None},
        )
        logits = o.logits[0, -1].float()
        if len(SUPPRESS):
            logits[SUPPRESS.to(logits.device)] = -float("inf")
        if step == 0 and len(BEGIN_SUPPRESS):
            logits[BEGIN_SUPPRESS.to(logits.device)] = -float("inf")
        if ignore_eot:
            logits[EOT] = -float("inf")
        nxt = int(logits.argmax())
        sync()
        step_s.append(time.perf_counter() - t0)
        if nxt == EOT:
            break
        out_ids.append(nxt)
        nxt_t = torch.tensor([[nxt]], device=device)
        ids = torch.cat([ids, nxt_t], dim=1)
        cur = nxt_t
        if use_cache:  # the returned KV cache (an EncoderDecoderCache in transformers 5.x)
            past = getattr(o, "cache", None)
            if past is None:
                past = getattr(o, "past_key_values", None)
    return {
        "text": tok.decode(out_ids, skip_special_tokens=True).strip(),
        "n_tokens": len(out_ids),
        "encoder_s": t_enc,
        "decoder_s": sum(step_s),
        "step_s": step_s,
    }


whisper_greedy(utts[0].audio[: 16000 * 5])  # warm-up
ar = [whisper_greedy(u.audio) for u in utts]
w_counts = word_counts([u.text for u in utts], [r["text"] for r in ar], normalize_en)
enc_total = sum(r["encoder_s"] for r in ar)
dec_total = sum(r["decoder_s"] for r in ar)
n_tok = sum(r["n_tokens"] for r in ar)
print(f"{WHISPER_ID} greedy  WER {w_counts.rate:.2%} on {len(utts)} utts")
print(
    f"encoder {enc_total:6.2f}s ({enc_total / len(ar) * 1e3:6.1f} ms/utt)  |  decoder {dec_total:6.2f}s "
    f"for {n_tok} tokens = {dec_total / n_tok * 1e3:.1f} ms/token"
)
print(f"decoder share of Whisper time: {dec_total / (enc_total + dec_total):.0%}")
print("\nREF:", utts[0].text, "\nHYP:", ar[0]["text"])

# %% [markdown]
# Sanity check: our hand-written loop should transcribe like `generate()` (same greedy decision rule,
# same suppressed tokens), and take about the same time.

# %%
with torch.inference_mode():
    feats = w_proc.feature_extractor(
        utts[1].audio, sampling_rate=16000, return_tensors="pt"
    ).input_features.to(device)
    gen_ids, t_gen = timed(
        whisper.generate, feats, language="en", task="transcribe", num_beams=1, do_sample=False
    )
gen_text = tok.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()
print("generate():", f"{t_gen:.2f}s |", gen_text[:120])
print("our loop:  ", f"{ar[1]['encoder_s'] + ar[1]['decoder_s']:.2f}s |", ar[1]["text"][:120])
print("same text after normalization:", normalize_en(gen_text) == normalize_en(ar[1]["text"]))

# %% [markdown]
# **What to notice**
# - Per utterance, the encoder runs **once**; the decoder runs **once per token** (50-120 times
#   here). Even though each decoder step is cheap, the sum usually dominates on CPU at batch size 1.
# - Look at `ms/token`: that is the price of every extra token. Long transcripts, verbose
#   punctuation and hallucinated repetitions all cost linear time.
# - Batching (Lecture 14) hides this on a GPU server by decoding many utterances in parallel, but
#   the number of *sequential* steps per utterance, which sets the latency a user feels, does not
#   change.

# %% [markdown]
# ## 2. A CTC model on the same audio: one forward pass
#
# `wav2vec2-base-960h` (95M parameters, trained on LibriSpeech 960 h) emits a distribution over
# characters for every 20 ms frame. Decoding is the repo's `greedy_decode`: argmax, collapse repeats,
# drop blanks (Lecture 02). No loop over tokens.

# %%
from transformers import Wav2Vec2ForCTC

c_proc = AutoProcessor.from_pretrained(CTC_ID)
ctc = Wav2Vec2ForCTC.from_pretrained(CTC_ID).to(device).float().eval()
BLANK = c_proc.tokenizer.pad_token_id  # wav2vec2's CTC blank is its <pad> token
DELIM = c_proc.tokenizer.word_delimiter_token  # "|" separates words


@torch.inference_mode()
def ctc_transcribe(audio: np.ndarray) -> dict:
    x = c_proc.feature_extractor(audio, sampling_rate=16000, return_tensors="pt").input_values.to(
        device
    )
    logits, t = timed(lambda: ctc(x).logits)
    lp = logits[0].float().log_softmax(-1).cpu().numpy()
    ids = greedy_decode(lp, blank=BLANK)
    text = "".join(c_proc.tokenizer.convert_ids_to_tokens(ids)).replace(DELIM, " ").strip()
    return {"text": text, "forward_s": t, "frames": lp.shape[0]}


ctc_transcribe(utts[0].audio[: 16000 * 5])  # warm-up
nar = [ctc_transcribe(u.audio) for u in utts]
c_counts = word_counts([u.text for u in utts], [r["text"] for r in nar], normalize_en)
ctc_total = sum(r["forward_s"] for r in nar)
audio_total = sum(u.audio.size for u in utts) / 16000
print(
    f"{CTC_ID}  WER {c_counts.rate:.2%}  |  {ctc_total:.2f}s total = {ctc_total / len(nar) * 1e3:.0f} ms/utt"
)
print(
    f"Whisper total {enc_total + dec_total:.2f}s  vs  CTC total {ctc_total:.2f}s  "
    f"(RTFx {audio_total / (enc_total + dec_total):.0f} vs {audio_total / ctc_total:.0f})"
)
print("\nREF:", utts[0].text, "\nCTC:", nar[0]["text"])

# %% [markdown]
# **What to notice**
# - Compare the two totals before you conclude anything. `wav2vec2-base` (95M parameters) runs one
#   forward pass over the whole utterance; `whisper-tiny` (39M) runs a tiny 8M encoder plus ~80-100
#   decoder steps. On a CPU at batch size 1, where cost tracks FLOPs, the bigger CTC model can be
#   *slower* in total (it was in our Apple-silicon laptop run). On a GPU, each decoder step costs a
#   roughly fixed few milliseconds of kernel launches and memory reads, so the sequential steps
#   dominate and the balance flips. "NAR is faster" is a claim about **sequential steps**; the
#   cost per step still matters.
# - The accuracy comparison is not apples to apples: wav2vec2-base-960h was trained on LibriSpeech
#   (in-domain here), Whisper on web-scale multilingual data. On out-of-domain audio the picture
#   changes; CTC's weakness is the missing language model (Lecture 06), which is what NAR *editing*
#   decoders try to add back.

# %% [markdown]
# ## 3. Latency vs transcript length
#
# ### 3a. Same audio, cropped to different durations
# We crop the longest utterance to 2…30 s and decode each crop with both models. We do not score
# the crops (no aligned references), we only time them.

# %%
long_audio = max(utts, key=lambda u: u.audio.size).audio
crop_s = [2, 4, 6, 8, 12, 16, 20, 25, 30]
sweep = []
for s in crop_s:
    a = long_audio[: int(s * 16000)]
    r_ar, r_ctc = whisper_greedy(a), ctc_transcribe(a)
    sweep.append(
        {
            "sec": min(s, a.size / 16000),
            "tokens": r_ar["n_tokens"],
            "enc": r_ar["encoder_s"],
            "dec": r_ar["decoder_s"],
            "ctc": r_ctc["forward_s"],
        }
    )
    print(
        f"{s:>3}s  tokens {r_ar['n_tokens']:>3}  whisper enc {r_ar['encoder_s'] * 1e3:6.1f} ms  "
        f"dec {r_ar['decoder_s'] * 1e3:7.1f} ms  |  ctc {r_ctc['forward_s'] * 1e3:6.1f} ms"
    )

# %% [markdown]
# ### 3b. Forced decoder steps, and what the KV cache buys
# Fix the encoder output (one utterance) and force exactly *k* decoder steps (EOT disabled). With the
# cache, cost should grow ~linearly in *k*; without it, every step re-reads the whole prefix and
# total cost grows ~quadratically.

# %%
ks = [16, 32, 64, 128, 192]
a = utts[0].audio
forced_cache = [whisper_greedy(a, max_new_tokens=k, ignore_eot=True)["decoder_s"] for k in ks]
forced_nocache = [
    whisper_greedy(a, max_new_tokens=k, ignore_eot=True, use_cache=False)["decoder_s"]
    for k in ks[:4]
]
for k, t1, t2 in zip(ks, forced_cache, [*forced_nocache, float("nan")], strict=True):
    print(
        f"k={k:>3}  with cache {t1 * 1e3:7.1f} ms ({t1 / k * 1e3:4.1f} ms/step)  |  "
        f"no cache {t2 * 1e3:7.1f} ms"
    )

# %%
try:
    import matplotlib

    if "ipykernel" not in sys.modules:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    ax[0].scatter(
        [r["n_tokens"] for r in ar],
        [(r["encoder_s"] + r["decoder_s"]) * 1e3 for r in ar],
        label=f"Whisper ({WHISPER_ID.split('/')[-1]}) AR",
    )
    ax[0].scatter(
        [r["n_tokens"] for r in ar],
        [r["forward_s"] * 1e3 for r in nar],
        marker="x",
        label="wav2vec2 CTC",
    )
    ax[0].set(
        xlabel="output tokens (Whisper BPE)",
        ylabel="latency per utterance (ms)",
        title="Real utterances",
    )
    ax[1].plot(
        [s["tokens"] for s in sweep],
        [(s["enc"] + s["dec"]) * 1e3 for s in sweep],
        "o-",
        label="Whisper total",
    )
    ax[1].plot(
        [s["tokens"] for s in sweep],
        [s["enc"] * 1e3 for s in sweep],
        "o--",
        label="Whisper encoder",
    )
    ax[1].plot(
        [s["tokens"] for s in sweep], [s["ctc"] * 1e3 for s in sweep], "x-", label="CTC forward"
    )
    ax[1].set(xlabel="output tokens (crop 2-30 s)", ylabel="ms", title="Same audio, cropped")
    ax[2].plot(ks, np.array(forced_cache) * 1e3, "o-", label="KV cache")
    ax[2].plot(ks[:4], np.array(forced_nocache) * 1e3, "s-", label="no cache")
    ax[2].set(xlabel="forced decoder steps k", ylabel="decoder ms", title="Decoder steps")
    for x in ax:
        x.grid(alpha=0.3)
        x.legend()
    fig.tight_layout()
    fig.savefig(OUT / "ar_vs_ctc_latency.png", dpi=120)
    print("saved", OUT / "ar_vs_ctc_latency.png")
    plt.show()
except ImportError:
    print("matplotlib not installed: skipping the plot (numbers above are the result)")

# %% [markdown]
# ### 3c. A two-parameter cost model
# Fit `latency = fixed + slope × x` on the crop sweep: x = output tokens for Whisper, x = seconds of
# audio for CTC. The slopes are the marginal costs you pay for "one more token" and "one more second".

# %%
tok_x = np.array([s["tokens"] for s in sweep], dtype=float)
sec_x = np.array([s["sec"] for s in sweep], dtype=float)
ar_y = np.array([(s["enc"] + s["dec"]) * 1e3 for s in sweep])
ctc_y = np.array([s["ctc"] * 1e3 for s in sweep])
ar_slope, ar_fixed = np.polyfit(tok_x, ar_y, 1)
ctc_slope, ctc_fixed = np.polyfit(sec_x, ctc_y, 1)
tok_per_sec = np.polyfit(sec_x, tok_x, 1)[0]
print(
    f"Whisper: {ar_fixed:6.1f} ms fixed + {ar_slope:5.2f} ms per output token "
    f"(~{tok_per_sec:.1f} tokens per second of this read speech -> {ar_slope * tok_per_sec:5.1f} ms per audio second)"
)
print(f"CTC    : {ctc_fixed:6.1f} ms fixed + {ctc_slope:5.2f} ms per audio second")

# %% [markdown]
# **What to notice**
# - Whisper's encoder line is flat: 2 s or 30 s of speech, it always encodes 30 s. Its total grows
#   with the number of tokens, i.e. with how much was *said*.
# - The CTC line grows with *audio duration* only. Which line is lower depends on model sizes and
#   hardware: compare the per-second slopes printed above, then rerun on a GPU runtime.
# - Without the KV cache the decoder becomes super-linear in the number of steps. Every serious AR
#   runtime (CTranslate2, vLLM, whisper.cpp) caches; NAR decoders don't need to.

# %% [markdown]
# ## 4. Counting sequential passes: AR vs CTC vs iterative refinement
#
# Latency at batch size 1 is roughly *(number of sequential network passes) × (cost per pass)*.
# Mask-predict / masked-diffusion decoders (MDM-ASR) and editing decoders (NLE, Granite Speech 4.1
# NAR) replace "one pass per token" with "a fixed number of passes over the whole sequence".

# %%
K_ITER = 4  # an illustrative small, fixed number of refinement passes (mask-predict style)
print(
    f"{'utt':>4} {'AR decoder passes':>18} {'CTC passes':>11} {'iterative (K=4)':>16} {'single-pass edit':>17}"
)
for i, r in enumerate(ar[:8]):
    print(f"{i:>4} {r['n_tokens']:>18} {1:>11} {K_ITER:>16} {1:>17}")
print(f"mean AR decoder passes per utterance: {np.mean([r['n_tokens'] for r in ar]):.0f}")

# %% [markdown]
# **What to notice**
# - The AR column grows with transcript length; the others are constants. Each NAR pass is more
#   expensive (it processes the whole sequence, often with a ~1B-parameter bidirectional editor),
#   so the real speedup is smaller than the ratio of passes; the NLE abstract reports a 27x
#   single-utterance speedup over its AR baseline.
# - The open question for NAR is accuracy, not speed: see the lecture's discussion of why CTC lacks
#   a language model and how editing a CTC hypothesis recovers most of it.
#
# ## Exercises
# See [Lecture 16, Exercises](https://github.com/tuandung222/modern-asr-lectures-winter-2026/blob/main/course/16_frontier/README.md#11-exercises):
# batch-size sweep, speculative decoding with a CTC draft, a toy mask-predict refiner, and
# reproducing a leaderboard row on a 200-utterance slice.
