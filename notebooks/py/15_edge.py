# %% [markdown]
# # Lecture 15 · Edge & on-device ASR: lab
#
# Everything here runs on a CPU, the way it would on a laptop, a phone-class board or a small
# server. You will:
#
# 1. run a **30M-parameter Vietnamese Zipformer transducer** (int8 ONNX) through **sherpa-onnx**
#    via the repo's `SherpaTranscriber`, and measure WER and RTFx with 1 and 4 threads;
# 2. run **Moonshine tiny** (English) twice: as an int8 ONNX export in sherpa-onnx and as the
#    float32 PyTorch model in `transformers`, on the same LibriSpeech slice;
# 3. **export your own model**: train the toy Conformer-CTC from Lecture 02/03 for a minute, export it
#    to ONNX, run it with ONNX Runtime, quantize it to int8 and compare size, latency and outputs.
#
# Downloads: ~26 MB (Vietnamese Zipformer) + ~108 MB (Moonshine tiny int8 ONNX) + ~110 MB (Moonshine
# tiny in transformers) + a few MB of audio. Runtime: a few minutes on a CPU.
#
# [Lecture text](https://github.com/tuandung222/modern-asr-lectures-winter-2026/blob/main/course/15_edge/README.md)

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
            "modern-asr[hf,sherpa] @ git+https://github.com/tuandung222/modern-asr-lectures-winter-2026",
        ],
        check=True,
    )

# %%
# Extra runtime packages for this lab (installed only if missing):
#   sherpa-onnx  - the edge ASR runtime (also pulled in by the [sherpa] extra)
#   onnxruntime  - runs our own exported ONNX model; onnx - graph I/O for quantization
#   onnxscript   - needed by torch.onnx.export's default (dynamo-based) exporter in recent PyTorch
for module, pip_name in [
    ("sherpa_onnx", "sherpa-onnx"),
    ("onnxruntime", "onnxruntime"),
    ("onnx", "onnx"),
    ("onnxscript", "onnxscript"),
]:
    if importlib.util.find_spec(module) is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pip_name], check=True)

# %%
import os
import tarfile
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch

from modern_asr.backends.engines import SherpaTranscriber
from modern_asr.bench.runner import iter_dataset
from modern_asr.metrics import char_counts, word_counts
from modern_asr.registry import datasets
from modern_asr.text import normalize

torch.set_num_threads(min(4, os.cpu_count() or 1))
device = "cuda" if torch.cuda.is_available() else "cpu"  # this lab is about the CPU on purpose
WORK = (
    Path("/content/edge_lab")
    if Path("/content").exists()
    else Path(tempfile.mkdtemp(prefix="edge_lab_"))
)
WORK.mkdir(parents=True, exist_ok=True)

import onnxruntime as ort
import sherpa_onnx

print(
    "torch",
    torch.__version__,
    "| onnxruntime",
    ort.__version__,
    "| sherpa-onnx",
    getattr(sherpa_onnx, "__version__", "?"),
)
print(
    "CPU cores:", os.cpu_count(), "| device (not used for edge runs):", device, "| work dir:", WORK
)

# %% [markdown]
# ### Helpers: download + extract a sherpa-onnx model archive, and a tiny scoring loop
#
# All official sherpa-onnx ASR models are published as `.tar.bz2` archives on the
# [`asr-models` release](https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models) of
# `k2-fsa/sherpa-onnx`. We download into a fresh directory and extract with tarfile's safe `data`
# filter (no absolute paths, no links outside the folder).

# %%
RELEASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models"


def fetch_sherpa_model(name: str) -> Path:
    """Download RELEASE/<name>.tar.bz2 once and return the extracted folder."""
    out = WORK / name
    if out.exists():
        return out
    archive = WORK / f"{name}.tar.bz2"
    t0 = time.perf_counter()
    urllib.request.urlretrieve(f"{RELEASE}/{name}.tar.bz2", archive)
    with tarfile.open(archive, "r:bz2") as tar:
        try:
            tar.extractall(WORK, filter="data")
        except TypeError:  # Python < 3.11.4 has no extraction filters
            tar.extractall(WORK)
    size_mb = archive.stat().st_size / 1e6
    archive.unlink()
    print(f"{name}: downloaded {size_mb:.0f} MB and extracted in {time.perf_counter() - t0:.1f}s")
    return out


def folder_mb(path: Path, pattern: str = "*") -> float:
    return sum(p.stat().st_size for p in path.rglob(pattern) if p.is_file()) / 1e6


def score(backend, utts, lang: str, label: str) -> dict:
    """Corpus WER/CER (normalized) and RTFx = total audio seconds / total compute seconds."""
    words = chars = None
    audio_s = compute_s = 0.0
    hyps = []
    for u in utts:
        out = backend.transcribe(u.audio, language=lang)
        hyps.append(out.text)
        wc = word_counts(u.text, out.text, lambda s: normalize(s, lang))
        cc = char_counts(u.text, out.text, lambda s: normalize(s, lang))
        words = wc if words is None else words + wc
        chars = cc if chars is None else chars + cc
        audio_s += out.audio_seconds
        compute_s += out.compute_seconds
    row = {
        "model": label,
        "n": len(utts),
        "WER": words.rate,
        "CER": chars.rate,
        "audio_s": audio_s,
        "compute_s": compute_s,
        "RTFx": audio_s / compute_s,
    }
    print(
        f"{label:<38} n={row['n']:<3} WER {row['WER']:6.2%}  CER {row['CER']:6.2%}  "
        f"RTFx {row['RTFx']:7.1f}  ({compute_s:.1f}s for {audio_s:.0f}s audio)"
    )
    return {**row, "hyps": hyps}


# %% [markdown]
# **What to notice**
# - The archive is the whole deployment unit: ONNX graphs + `tokens.txt` (+ test wavs). No Python
#   model code is needed at inference time, which is exactly what makes it portable to C++, Android,
#   iOS or WebAssembly.

# %% [markdown]
# ## 1. A Vietnamese Zipformer transducer in sherpa-onnx
#
# Model: `sherpa-onnx-zipformer-vi-30M-int8-2026-02-09`, an int8 ONNX export of
# [hynt/Zipformer-30M-RNNT-6000h](https://huggingface.co/hynt/Zipformer-30M-RNNT-6000h) (~30M
# parameters, RNN-T loss, ~6000 h of Vietnamese per its model card; license **CC BY-NC-ND 4.0**, so
# non-commercial use only). Offline (non-streaming) model: `OfflineRecognizer.from_transducer`.
#
# Caveat: its model card lists FLEURS among the training sets, so a low WER on FLEURS test below is
# not a clean held-out number. We use it to learn the mechanics; benchmark your own domain audio.

# %%
vi_dir = fetch_sherpa_model("sherpa-onnx-zipformer-vi-30M-int8-2026-02-09")
print(sorted(p.name for p in vi_dir.iterdir()))
print(f"model files on disk: {folder_mb(vi_dir, '*.onnx'):.1f} MB")


def vi_zipformer(num_threads: int) -> SherpaTranscriber:
    # Same shape as the `zipformer-vi-sherpa` entry in configs/models.yaml:
    # backend "sherpa", options {factory, kwargs}. Equivalent: load_backend("zipformer-vi-sherpa", kwargs=...)
    return SherpaTranscriber(
        factory="from_transducer",
        kwargs={
            "encoder": str(vi_dir / "encoder.int8.onnx"),
            "decoder": str(vi_dir / "decoder.onnx"),
            "joiner": str(vi_dir / "joiner.int8.onnx"),
            "tokens": str(vi_dir / "tokens.txt"),
            "num_threads": num_threads,
            "decoding_method": "greedy_search",
        },
    )


vi_utts = list(iter_dataset(datasets()["fleurs-vi"], limit=20))
print(
    f"{len(vi_utts)} FLEURS-vi utterances, {sum(u.audio.size for u in vi_utts) / 16000:.0f} s of audio"
)

asr = vi_zipformer(1)
asr.transcribe(vi_utts[0].audio)  # warm-up: first call pays one-off allocation costs
results = [score(asr, vi_utts, "vi", "zipformer-vi-30M int8, 1 thread")]
asr4 = vi_zipformer(4)
asr4.transcribe(vi_utts[0].audio)
results.append(score(asr4, vi_utts, "vi", "zipformer-vi-30M int8, 4 threads"))

for u, h in list(zip(vi_utts, results[0]["hyps"], strict=True))[:3]:
    print("\nREF:", u.text, "\nHYP:", h)

# %% [markdown]
# **What to notice**
# - The model outputs UPPERCASE text; scoring still works because `normalize_vi` lowercases (NFC)
#   and unifies tone placement on both sides. Always normalize before you compare.
# - Thread scaling is sub-linear: a 30M model on one short utterance leaves little to parallelize.
#   On a free Colab VM (2 vCPUs) 4 threads can even be slower than 1. Measure on your target device.
# - For reference, this repo measured `whisper-tiny` at 72% WER on 20 FLEURS-vi utterances (CPU),
#   see `docs/LECTURE_STYLE.md`. A small *specialised* model beats a small *general* one by a wide
#   margin, with the contamination caveat above.

# %% [markdown]
# ## 2. Moonshine tiny: int8 ONNX (sherpa-onnx) vs float32 PyTorch (transformers)
#
# Moonshine (Useful Sensors, Oct 2024) is an English encoder-decoder designed for edge devices: its
# encoder works on the raw waveform with **no padding to 30 s**, so compute scales with the input
# length. We run the same 27M-parameter `moonshine-tiny` two ways on LibriSpeech test-clean.
#
# The registered LibriSpeech mirror is sorted longest-first; we keep utterances ≤ 30 s.

# %%
en_utts = [
    u
    for u in iter_dataset(datasets()["librispeech-test-clean"], limit=29)
    if u.audio.size <= 30 * 16000
][:20]
print(
    f"{len(en_utts)} LibriSpeech utterances, {sum(u.audio.size for u in en_utts) / 16000:.0f} s of audio"
)

ms_dir = fetch_sherpa_model("sherpa-onnx-moonshine-tiny-en-int8")
print(sorted(p.name for p in ms_dir.iterdir()))
print(f"model files on disk: {folder_mb(ms_dir, '*.onnx'):.1f} MB")

ms_onnx = SherpaTranscriber(
    factory="from_moonshine",
    kwargs={
        "preprocessor": str(ms_dir / "preprocess.onnx"),
        "encoder": str(ms_dir / "encode.int8.onnx"),
        "uncached_decoder": str(ms_dir / "uncached_decode.int8.onnx"),
        "cached_decoder": str(ms_dir / "cached_decode.int8.onnx"),
        "tokens": str(ms_dir / "tokens.txt"),
        "num_threads": 4,
    },
)
ms_onnx.transcribe(en_utts[0].audio)
results.append(score(ms_onnx, en_utts, "en", "moonshine-tiny int8 ONNX (sherpa), 4 thr"))

# %%
from transformers import AutoProcessor, MoonshineForConditionalGeneration

from modern_asr.backends.base import BaseTranscriber, Transcript


class MoonshineHF(BaseTranscriber):
    """Minimal adapter following the model card: cap generated tokens at ~6.5 tokens/second of audio
    to stop the decoder from looping (a real failure mode of small AED models)."""

    name = "moonshine-hf"

    def __init__(self, model_id: str = "UsefulSensors/moonshine-tiny"):
        super().__init__(model_id)
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = MoonshineForConditionalGeneration.from_pretrained(model_id).float().eval()

    def _run(self, audio: np.ndarray, language: str | None) -> Transcript:
        inputs = self.processor.feature_extractor(
            audio, sampling_rate=16000, return_tensors="pt", return_attention_mask=True
        )
        max_len = max(8, int(audio.size / 16000 * 6.5))
        with torch.inference_mode():
            ids = self.model.generate(**inputs, max_length=max_len)
        text = self.processor.tokenizer.batch_decode(ids, skip_special_tokens=True)[0]
        return Transcript(text=text.strip(), language=language)


torch.set_num_threads(min(4, os.cpu_count() or 1))
ms_hf = MoonshineHF()
n_params = sum(p.numel() for p in ms_hf.model.parameters())
print(
    f"moonshine-tiny (PyTorch): {n_params / 1e6:.1f}M parameters, "
    f"{n_params * 4 / 1e6:.0f} MB in float32"
)
ms_hf.transcribe(en_utts[0].audio)
results.append(score(ms_hf, en_utts, "en", "moonshine-tiny fp32 PyTorch, 4 thr"))

agree = sum(
    normalize(a) == normalize(b)
    for a, b in zip(results[-2]["hyps"], results[-1]["hyps"], strict=True)
)
print(
    f"\nint8 ONNX and fp32 PyTorch outputs identical (normalized) on {agree}/{len(en_utts)} utterances"
)

# %% [markdown]
# **What to notice**
# - Same weights, two runtimes. Compare the WER columns to see what (if anything) int8 cost you, and
#   count how many transcripts changed at all: int8 rounding flips a few greedy decisions, and an
#   autoregressive decoder then continues from a different prefix.
# - Check the disk sizes: this sherpa-onnx export ships *two* int8 decoder graphs (uncached for the
#   first step, cached for the following steps) plus a preprocessor, so the folder is not smaller
#   than the float32 checkpoint. "int8" does not automatically mean "4x smaller download"; look at
#   what is actually in the archive.
# - Moonshine on 25-30 s utterances is near the edge of what it was designed for (live captions and
#   voice commands are short). Exercise 2 of the lecture asks you to plot RTFx against duration.

# %% [markdown]
# ## 3. Export your own model: PyTorch → ONNX → int8
#
# `train_toy_ctc` (Lecture 02) returns metrics, not the model, so we rebuild the same pieces inline:
# `ToneSpeech` data, a 2-layer `ConformerCTC` (d_model 96) and PyTorch's CTC loss, ~300 steps.

# %%
from modern_asr.data.toy import ToneSpeech, ids_to_text
from modern_asr.decoding import greedy_decode
from modern_asr.metrics import wer
from modern_asr.models import ConformerCTC

torch.manual_seed(0)
data = ToneSpeech(seed=0)
toy = ConformerCTC(data.vocab_size, n_mels=40, d_model=96, n_layers=2, heads=4)
opt = torch.optim.AdamW(toy.parameters(), lr=2e-3, weight_decay=1e-2)
steps = 300
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps, pct_start=0.15)
t0 = time.perf_counter()
toy.train()
for step in range(1, steps + 1):
    b = data.batch(16)
    lp, out_len = toy(b["feats"], b["lengths"])
    loss = torch.nn.functional.ctc_loss(
        lp.transpose(0, 1), b["targets"], out_len, b["target_lengths"], blank=0
    )
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(toy.parameters(), 1.0)
    opt.step()
    sched.step()
    if step % 100 == 0:
        print(f"step {step}  ctc_loss {loss.item():.3f}")
toy.eval()
print(
    f"trained in {time.perf_counter() - t0:.0f}s, "
    f"{sum(p.numel() for p in toy.parameters()) / 1e3:.0f}k parameters"
)

# %% [markdown]
# ### 3a. Export to ONNX with a dynamic time axis
#
# Edge runtimes see utterances of any length, so the time dimension must be symbolic. Dropout is
# off in `eval()`. We first try PyTorch's default exporter (`dynamo=True`, uses `torch.export`) and
# fall back to the legacy TorchScript exporter if that fails on your PyTorch version.

# %%
fp32_path = WORK / "toy_conformer_ctc.onnx"
example = data.batch(1)
args = (example["feats"], example["lengths"])
try:
    T = torch.export.Dim("T", min=16, max=4000)
    torch.onnx.export(
        toy,
        args,
        fp32_path,
        dynamo=True,
        input_names=["feats", "lengths"],
        output_names=["log_probs", "out_lengths"],
        dynamic_shapes=({1: T}, None),
    )
    exporter = "dynamo"
except Exception as e:
    print(
        "dynamo export failed, falling back to TorchScript exporter:",
        type(e).__name__,
        str(e)[:200],
    )
    torch.onnx.export(
        toy,
        args,
        fp32_path,
        dynamo=False,
        opset_version=17,
        input_names=["feats", "lengths"],
        output_names=["log_probs", "out_lengths"],
        dynamic_axes={"feats": {1: "T"}, "log_probs": {1: "T_out"}},
    )
    exporter = "torchscript"
print(
    f"exported with {exporter}: {fp32_path.name} {fp32_path.stat().st_size / 1e6:.2f} MB "
    f"(+ external data: {folder_mb(WORK, 'toy_conformer_ctc.onnx.data'):.2f} MB)"
)

# %% [markdown]
# ### 3b. Run with ONNX Runtime and check it matches PyTorch


# %%
def ort_session(path: Path, threads: int = 1) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


sess = ort_session(fp32_path)
print("inputs:", [(i.name, i.shape, i.type) for i in sess.get_inputs()])

check = ToneSpeech(seed=123)
max_diff = 0.0
for _ in range(5):  # different lengths exercise the dynamic axis
    b = check.batch(1)
    with torch.inference_mode():
        ref_lp, _ = toy(b["feats"], b["lengths"])
    onnx_lp = sess.run(
        ["log_probs"], {"feats": b["feats"].numpy(), "lengths": b["lengths"].numpy()}
    )[0]
    max_diff = max(max_diff, float(np.abs(onnx_lp - ref_lp.numpy()).max()))
print(f"max |PyTorch - ONNX| over 5 utterances of different length: {max_diff:.2e}")

# %% [markdown]
# ### 3c. Dynamic int8 quantization
#
# `quantize_dynamic` stores weights of the selected ops as int8 and quantizes activations on the fly
# at run time (no calibration data). We restrict it to `MatMul` (the linear layers), the common
# choice for transformer-style ASR exports; convolutions stay in float32.

# %%
from onnxruntime.quantization import QuantType, quantize_dynamic

int8_path = WORK / "toy_conformer_ctc.int8.onnx"
quantize_dynamic(
    str(fp32_path), str(int8_path), weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul"]
)


def onnx_mb(path: Path) -> float:
    data_file = Path(str(path) + ".data")
    return (path.stat().st_size + (data_file.stat().st_size if data_file.exists() else 0)) / 1e6


sess8 = ort_session(int8_path)
eval_set = ToneSpeech(seed=1000)
batch = [eval_set.batch(1) for _ in range(64)]


def evaluate(run) -> tuple[float, float, list[str]]:
    refs, hyps, secs = [], [], 0.0
    for b in batch:
        t0 = time.perf_counter()
        lp = run(b)
        secs += time.perf_counter() - t0
        refs.append(" ".join(ids_to_text(b["targets"][0, : b["target_lengths"][0]].tolist())))
        hyps.append(" ".join(ids_to_text(greedy_decode(lp))))
    return wer(refs, hyps), secs / len(batch) * 1e3, hyps


def run_torch(b):
    with torch.inference_mode():
        return toy(b["feats"], b["lengths"])[0][0].numpy()


torch.set_num_threads(1)  # same single thread for all three, a fair edge-style comparison
rows = []
for label, run, size in [
    ("PyTorch fp32", run_torch, sum(p.numel() for p in toy.parameters()) * 4 / 1e6),
    (
        "ONNX Runtime fp32",
        lambda b: sess.run(
            ["log_probs"], {"feats": b["feats"].numpy(), "lengths": b["lengths"].numpy()}
        )[0][0],
        onnx_mb(fp32_path),
    ),
    (
        "ONNX Runtime int8",
        lambda b: sess8.run(
            ["log_probs"], {"feats": b["feats"].numpy(), "lengths": b["lengths"].numpy()}
        )[0][0],
        onnx_mb(int8_path),
    ),
]:
    run(batch[0])  # warm-up
    ser, ms, hyps = evaluate(run)
    rows.append((label, size, ms, ser, hyps))
    print(f"{label:<18} size {size:5.2f} MB   {ms:6.2f} ms/utt   symbol error rate {ser:6.2%}")

same = sum(a == b for a, b in zip(rows[1][4], rows[2][4], strict=True))
print(f"\nint8 greedy output identical to fp32 ONNX on {same}/{len(batch)} utterances")
torch.set_num_threads(min(4, os.cpu_count() or 1))

# %% [markdown]
# **What to notice**
# - ONNX fp32 should match PyTorch to ~1e-5: if it doesn't, the export is wrong (typically a shape
#   that was baked in as a constant). Always run this parity check before quantizing.
# - Weight-only savings: MatMul weights shrink ~4x; convolutions, embeddings and LayerNorms do not,
#   so the file shrinks by less than 4x. For a model this tiny, int8 may not be faster: the dynamic
#   activation quantization overhead competes with very small matrix multiplies. On real 30M-600M
#   models the balance tips towards int8.
# - The symbol error rate barely moves; on real speech, measure WER on *your* data before shipping.

# %% [markdown]
# ## 4. Summary table

# %%
print(f"{'model':<40} {'WER':>7} {'RTFx':>8}")
for r in results:
    print(f"{r['model']:<40} {r['WER']:7.2%} {r['RTFx']:8.1f}")
print(
    "\nModel files on disk (MB): zipformer-vi int8",
    f"{folder_mb(vi_dir, '*.onnx'):.0f} | moonshine-tiny int8 {folder_mb(ms_dir, '*.onnx'):.0f}"
    f" | moonshine-tiny fp32 ~{n_params * 4 / 1e6:.0f}",
)

# %% [markdown]
# **What to notice**
# - RTFx here is per-utterance, batch size 1, on this machine's CPU: the number that matters for an
#   on-device app. Server RTFx (batched, GPU) in Lecture 14 is a different quantity.
# - Results vary with CPU model, thread count and background load; repeat each measurement and
#   report the machine.
#
# ## Exercises
# See [Lecture 15, Exercises](https://github.com/tuandung222/modern-asr-lectures-winter-2026/blob/main/course/15_edge/README.md#9-exercises):
# streaming Zipformer first-partial latency, Silero VAD in front of the recognizer, whisper.cpp
# GGUF quantization levels, and a browser (WebAssembly) demo.
