# colab: gpu
# %% [markdown]
# # Lecture 13 · Quantization & efficiency: lab
# We measure what quantization really costs and buys, on English *and* Vietnamese:
#
# 1. **CTranslate2 / faster-whisper** at several `compute_type`s (GPU: `float16`, `int8_float16`,
#    `int8`; CPU: `float32`, `int8`) on ~30 FLEURS-vi + ~30 LibriSpeech utterances: WER, RTFx, memory,
#    size on disk. Each configuration runs in a **fresh subprocess** so memory numbers are not polluted
#    by the previous run's allocator cache (and a CUDA library problem cannot crash the notebook).
# 2. **PyTorch dynamic int8** (`quantize_dynamic` on every `nn.Linear`) of HF `whisper-tiny` on CPU:
#    state-dict size, latency and WER versus float32.
#
# [Lecture text](https://github.com/tuandung222/modern-asr-lectures-winter-2026/blob/main/course/13_quantization/README.md)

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
            "modern-asr[hf,faster-whisper] @ git+https://github.com/tuandung222/modern-asr-lectures-winter-2026",
        ],
        check=True,
    )
if importlib.util.find_spec("faster_whisper") is None:  # CTranslate2 Whisper
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "faster-whisper"], check=True)

# %%
import json
import shutil
import tempfile
import textwrap
import time
from pathlib import Path

import numpy as np
import torch

from modern_asr.bench.runner import iter_dataset
from modern_asr.metrics import wer
from modern_asr.registry import datasets
from modern_asr.text import normalize

device = "cuda" if torch.cuda.is_available() else "cpu"
ON_GPU = device == "cuda"
N_PER_SET = 30
FW_MODEL = "base" if ON_GPU else "tiny"  # faster-whisper model size (Systran CT2 conversions)
RUN_TURBO = ON_GPU  # also try large-v3-turbo (~1.6 GB download) on GPU
WORK = Path(tempfile.mkdtemp(prefix="masr13_"))
print(f"device={device}  faster-whisper model={FW_MODEL}  work dir={WORK}")
if ON_GPU:
    print(torch.cuda.get_device_name(0))

# %% [markdown]
# ## 1. Evaluation data: 30 Vietnamese + 30 English utterances
# Quantization often costs nothing on clean read English and something on accented, noisy or
# non-English speech, so we always measure both.

# %%
t0 = time.perf_counter()
utts = []
for key in ("fleurs-vi", "librispeech-test-clean"):
    spec = datasets()[key]
    for u in iter_dataset(spec, limit=N_PER_SET):
        utts.append({"set": key, "lang": spec.lang, "audio": u.audio, "text": u.text})
audio_seconds = {
    k: sum(u["audio"].size for u in utts if u["set"] == k) / 16_000
    for k in ("fleurs-vi", "librispeech-test-clean")
}
print(
    f"loaded {len(utts)} utterances in {time.perf_counter() - t0:.0f}s; audio seconds: {audio_seconds}"
)

npz_path = WORK / "eval.npz"
np.savez(npz_path, **{f"a{i}": u["audio"] for i, u in enumerate(utts)})
(WORK / "langs.json").write_text(json.dumps([u["lang"] for u in utts]))

# %% [markdown]
# ## 2. A worker that measures one configuration in its own process
# The worker loads `WhisperModel(size, device, compute_type)`, warms up on one second of silence,
# transcribes every utterance (greedy, `beam_size=1`, to keep the lab short; production default is
# 5; `temperature=0.0` disables faster-whisper's sampling fallback so reruns are deterministic), and reports hypotheses, compute time, peak CPU RSS and, on GPU, this process's VRAM as seen by
# `nvidia-smi`. faster-whisper's `transcribe` accepts a 1-D float32 NumPy array at 16 kHz directly.
#
# On some machines CTranslate2 cannot find cuDNN 9 / cuBLAS 12 even though PyTorch can. The worker
# first tries to preload the libraries shipped in the `nvidia-*` pip wheels (the same trick as setting
# `LD_LIBRARY_PATH`, see the faster-whisper README); if CUDA still fails we fall back to CPU-only rows.

# %%
WORKER = WORK / "fw_worker.py"
WORKER.write_text(
    textwrap.dedent("""
    import ctypes, glob, json, os, resource, subprocess, sys, time
    import numpy as np

    def preload_nvidia_libs():
        try:
            import nvidia
        except ImportError:
            return
        roots = [os.path.join(p, sub, "lib") for p in nvidia.__path__ for sub in ("cublas", "cudnn")]
        libs = sorted(f for r in roots for f in glob.glob(os.path.join(r, "lib*.so*")))
        for _ in range(2):  # second pass resolves inter-library dependencies
            for lib in libs:
                try:
                    ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass

    def gpu_mem_mb():
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=10).stdout
        except Exception:
            return None
        for line in out.strip().splitlines():
            pid, mem = [x.strip() for x in line.split(",")]
            if pid == str(os.getpid()):
                return float(mem)
        return None

    cfg = json.loads(sys.argv[1])
    if cfg["device"] == "cuda":
        preload_nvidia_libs()
    from faster_whisper import WhisperModel

    data = np.load(cfg["npz"])
    audios = [data[f"a{i}"] for i in range(len(data.files))]
    langs = json.load(open(cfg["langs"]))
    t = time.perf_counter()
    model = WhisperModel(cfg["model"], device=cfg["device"], compute_type=cfg["compute_type"])
    load_s = time.perf_counter() - t
    list(model.transcribe(np.zeros(16000, np.float32), language="en", beam_size=1)[0])  # warm-up
    hyps, compute = [], []
    for audio, lang in zip(audios, langs):
        t = time.perf_counter()
        segments, _ = model.transcribe(audio, language=lang, beam_size=1, temperature=0.0,
                                       condition_on_previous_text=False)
        text = " ".join(s.text.strip() for s in segments)  # the generator runs the decoder here
        compute.append(time.perf_counter() - t)
        hyps.append(text)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_mb = rss / 1024 if sys.platform.startswith("linux") else rss / 1024 / 1024
    print("RESULT " + json.dumps({"hyps": hyps, "compute": compute, "load_s": load_s,
                                  "rss_mb": rss_mb, "gpu_mb": gpu_mem_mb() if cfg["device"] == "cuda" else None}))
""")
)
print("worker written:", WORKER)


def run_config(model, dev, compute_type, timeout=1800):
    cfg = {
        "model": model,
        "device": dev,
        "compute_type": compute_type,
        "npz": str(npz_path),
        "langs": str(WORK / "langs.json"),
    }
    t = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, str(WORKER), json.dumps(cfg)],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")]
    if proc.returncode != 0 or not lines:
        print(f"  FAILED {model}/{dev}/{compute_type} (exit {proc.returncode}):")
        print(textwrap.indent((proc.stderr or proc.stdout)[-1500:], "    "))
        return None
    res = json.loads(lines[-1][len("RESULT ") :])
    res.update(model=model, device=dev, compute_type=compute_type, wall_s=time.perf_counter() - t)
    return res


# %% [markdown]
# ## 3. Size on disk
# The Systran CTranslate2 conversions are stored in float16; CTranslate2 converts the weights to the
# requested `compute_type` **at load time**. So the download is the same for every row below: the
# savings show up in memory and speed, not on disk (unless you convert with `ct2-transformers-converter
# --quantization int8` yourself).

# %%
from faster_whisper.utils import download_model

disk_mb = {}
for size in [FW_MODEL] + (["large-v3-turbo"] if RUN_TURBO else []):
    try:
        path = Path(download_model(size))
        disk_mb[size] = sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e6
        print(f"{size:<16} {disk_mb[size]:8.1f} MB  ({path})")
    except Exception as e:  # network hiccup: the table just shows n/a
        print(f"{size}: could not download ({e})")

# %% [markdown]
# ## 4. Run the grid
# GPU rows first. If the first CUDA configuration fails, we skip the others and keep the CPU rows.

# %%
configs = []
if ON_GPU:
    configs += [(FW_MODEL, "cuda", ct) for ct in ("float16", "int8_float16", "int8")]
    if RUN_TURBO:
        configs += [("large-v3-turbo", "cuda", ct) for ct in ("float16", "int8_float16")]
    configs += [(FW_MODEL, "cpu", "int8")]
else:
    configs += [(FW_MODEL, "cpu", ct) for ct in ("float32", "int8")]

results = []
cuda_ok = True
for model_size, dev, ct in configs:
    if dev == "cuda" and not cuda_ok:
        continue
    print(f"running {model_size} / {dev} / {ct} ...")
    res = run_config(model_size, dev, ct)
    if res is None:
        if dev == "cuda":
            cuda_ok = False
            print("  -> CTranslate2 cannot use this GPU here; continuing with CPU rows only.")
        continue
    results.append(res)
    print(f"  done in {res['wall_s']:.0f}s")


# %%
def score(res):
    rows = {}
    for key in ("fleurs-vi", "librispeech-test-clean"):
        idx = [i for i, u in enumerate(utts) if u["set"] == key]
        refs = [utts[i]["text"] for i in idx]
        hyps = [res["hyps"][i] for i in idx]
        lang = utts[idx[0]]["lang"]
        rows[key] = (
            wer(refs, hyps, lambda s, lang=lang: normalize(s, lang)),
            audio_seconds[key] / sum(res["compute"][i] for i in idx),
        )
    return rows


header = (
    f"{'model':<15}{'device':<7}{'compute_type':<14}{'VI WER':>8}{'EN WER':>8}"
    f"{'RTFx VI':>9}{'RTFx EN':>9}{'VRAM MB':>9}{'RSS MB':>8}{'disk MB':>9}"
)
print(header)
print("-" * len(header))
table = []
for res in results:
    s = score(res)
    vram = f"{res['gpu_mb']:.0f}" if res.get("gpu_mb") else "n/a"
    disk = f"{disk_mb[res['model']]:.0f}" if res["model"] in disk_mb else "n/a"
    print(
        f"{res['model']:<15}{res['device']:<7}{res['compute_type']:<14}"
        f"{s['fleurs-vi'][0]:8.1%}{s['librispeech-test-clean'][0]:8.1%}"
        f"{s['fleurs-vi'][1]:9.1f}{s['librispeech-test-clean'][1]:9.1f}"
        f"{vram:>9}{res['rss_mb']:8.0f}{disk:>9}"
    )
    table.append((res, s))

# %% [markdown]
# **What to notice:**
# - WER deltas between `float16` and `int8_float16` are usually small; check whether the Vietnamese
#   column moves more than the English one. With 30 utterances per set, a difference of one or two
#   points is within noise (lecture 11).
# - RTFx depends on the GPU, the batch size (here 1) and the beam size; a T4 and an H100 give very
#   different numbers. VRAM includes the CUDA context, so it never shrinks 4×.
# - `VRAM MB` is `n/a` when `nvidia-smi` cannot see per-process usage (common in containers).

# %%
try:
    import matplotlib.pyplot as plt

    if table:
        fig, ax = plt.subplots(figsize=(6, 4))
        for res, s in table:
            label = f"{res['model']}/{res['device']}/{res['compute_type']}"
            for key, marker in (("fleurs-vi", "o"), ("librispeech-test-clean", "s")):
                ax.scatter(s[key][1], s[key][0] * 100, marker=marker)
                ax.annotate(f"{label} ({key[:5]})", (s[key][1], s[key][0] * 100), fontsize=7)
        ax.set_xscale("log")
        ax.set_xlabel("RTFx (higher = faster, log scale)")
        ax.set_ylabel("WER %")
        ax.set_title("faster-whisper: accuracy vs speed (o = VI, s = EN)")
        plt.tight_layout()
        plt.show()
except ImportError:
    pass

# %% [markdown]
# ## 5. PyTorch dynamic int8 on CPU
# `torch.ao.quantization.quantize_dynamic` replaces each `nn.Linear` with a version that stores int8
# weights and quantizes activations on the fly, per batch. It is CPU-only and needs no calibration
# data. Recent PyTorch docs ask users to migrate to `torchao`'s `quantize_` API; the cell falls back
# to torchao if `torch.ao.quantization` is gone, and skips with a message if neither works.
#
# We use HF `openai/whisper-tiny` greedy decoding on 10 VI + 10 EN utterances.

# %%
import copy
import io

from transformers import WhisperForConditionalGeneration, WhisperProcessor

engines = torch.backends.quantized.supported_engines
for eng in ("x86", "fbgemm", "qnnpack"):
    if eng in engines:
        torch.backends.quantized.engine = eng
        break
print("quantized engine:", torch.backends.quantized.engine)

hf_id = "openai/whisper-tiny"
hf_proc = WhisperProcessor.from_pretrained(hf_id)
fp32 = WhisperForConditionalGeneration.from_pretrained(hf_id).float().eval()


def quantize_int8(m):
    m = copy.deepcopy(m)
    try:
        from torch.ao.quantization import quantize_dynamic

        return quantize_dynamic(
            m, {torch.nn.Linear}, dtype=torch.qint8
        ), "torch.ao quantize_dynamic"
    except (ImportError, AttributeError):
        pass
    try:
        from torchao.quantization import Int8DynamicActivationInt8WeightConfig, quantize_

        quantize_(m, Int8DynamicActivationInt8WeightConfig())
        return m, "torchao quantize_"
    except Exception as e:
        print("no dynamic int8 path available:", e)
        return None, "unavailable"


int8, how = quantize_int8(fp32)
print("int8 via:", how)

# Where are the parameters? Dynamic quantization only touches nn.Linear.
emb = fp32.model.decoder.embed_tokens.weight.numel()
lin = sum(
    mod.weight.numel()
    for name, mod in fp32.named_modules()
    if isinstance(mod, torch.nn.Linear) and name != "proj_out"
)
total = sum(p.numel() for p in fp32.parameters())
print(
    f"total {total / 1e6:.1f}M params: token embedding {emb / 1e6:.1f}M (stays fp32), "
    f"Linear layers {lin / 1e6:.1f}M (-> int8), proj_out is tied to the embedding"
)


def state_dict_mb(m):
    buf = io.BytesIO()
    torch.save(m.state_dict(), buf)
    return buf.tell() / 1e6


sub = [u for u in utts if u["set"] == "fleurs-vi"][:10] + [
    u for u in utts if u["set"] != "fleurs-vi"
][:10]


@torch.no_grad()
def hf_eval(m):
    hyps, secs = [], 0.0
    for u in sub:
        feats = hf_proc.feature_extractor(
            u["audio"], sampling_rate=16_000, return_tensors="pt"
        ).input_features
        t = time.perf_counter()
        ids = m.generate(input_features=feats, language=u["lang"], task="transcribe")
        secs += time.perf_counter() - t
        hyps.append(hf_proc.tokenizer.decode(ids[0], skip_special_tokens=True))
    out = {}
    for key in ("fleurs-vi", "librispeech-test-clean"):
        idx = [i for i, u in enumerate(sub) if u["set"] == key]
        lang = sub[idx[0]]["lang"]
        out[key] = wer(
            [sub[i]["text"] for i in idx],
            [hyps[i] for i in idx],
            lambda s, lang=lang: normalize(s, lang),
        )
    total_audio = sum(u["audio"].size for u in sub) / 16_000
    return out, total_audio / secs


rows = [("float32", fp32)] + ([("int8 dynamic", int8)] if int8 is not None else [])
print(f"{'weights':<14}{'size MB':>9}{'VI WER':>8}{'EN WER':>8}{'RTFx':>7}")
for name, m in rows:
    try:
        w, rtfx = hf_eval(m)
        print(
            f"{name:<14}{state_dict_mb(m):9.1f}{w['fleurs-vi']:8.1%}{w['librispeech-test-clean']:8.1%}{rtfx:7.1f}"
        )
    except Exception as e:  # e.g. a quantized kernel missing on this CPU
        print(f"{name:<14} failed: {type(e).__name__}: {e}")

# %% [markdown]
# **What to notice:**
# - The int8 state dict is smaller, but nowhere near 4×: in whisper-tiny about half of the parameters
#   are the token embedding (51,865 × 384), which `quantize_dynamic` leaves in float32, and the output
#   projection `proj_out` (tied to that embedding in fp32) becomes a *separate* int8 copy. On large
#   models, where Linear layers dominate, the ratio approaches 4×.
# - CPU speed gains depend on the CPU (x86 `fbgemm`/`x86` vs ARM `qnnpack` kernels), the thread count
#   and how much time `generate` spends outside Linear layers; at batch 1 on a tiny model they can be
#   small or even negative.
# - Dynamic per-tensor int8 is the crudest scheme; WER can move noticeably on 10 utterances per
#   language. Treat these as smoke-test numbers and rerun with more data before concluding.

# %%
shutil.rmtree(WORK, ignore_errors=True)  # keep the Hub cache, drop our temp files
print("cleaned", WORK)

# %% [markdown]
# ## Exercises
# See [the lecture](https://github.com/tuandung222/modern-asr-lectures-winter-2026/blob/main/course/13_quantization/README.md#9-exercises):
# extend the grid to `beam_size=5` and to batched inference, run 300 utterances to shrink the error
# bars, and compare against vLLM FP8 for a speech-LLM.
