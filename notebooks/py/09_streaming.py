# %% [markdown]
# # Lecture 09 · Streaming ASR: lab
#
# We turn an offline Whisper model into a streaming recognizer with the repo's `StreamingSession`
# (energy VAD + endpointing + periodic re-decoding + LocalAgreement), feed it a ~25 s "microphone"
# stream in 100 ms chunks, and measure what users actually feel: time to first partial, time to
# final text, how often the screen text is rewritten, and how much compute we burn. We then sweep
# `step_s` and `agreement_n`, look inside the VAD, and show why a chunked, cache-aware encoder does
# not need to recompute the past.
#
# Runs on CPU (whisper-tiny, a few minutes). A GPU makes it faster and switches to whisper-base.
#
# [Lecture text](https://github.com/tuandung222/modern-asr-lectures-winter-2026/blob/main/course/09_streaming/README.md)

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
import hashlib
import tempfile
import time
from pathlib import Path

import matplotlib

if "ipykernel" not in sys.modules:  # plain `python 09_streaming.py`: draw off-screen, never block
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from modern_asr.audio import log_mel
from modern_asr.bench.runner import iter_dataset
from modern_asr.metrics import wer
from modern_asr.models import ConformerCTC, chunk_attention_mask
from modern_asr.registry import DatasetSpec, datasets, load_backend
from modern_asr.streaming import (
    Endpointer,
    EnergyVAD,
    StreamingConfig,
    StreamingSession,
    common_prefix,
)
from modern_asr.text import normalize

device = "cuda" if torch.cuda.is_available() else "cpu"
SR = 16_000
LANG = "en"  # set to "vi" to stream FLEURS Vietnamese instead (whisper-tiny is weak on vi: prefer a GPU)
MODEL = "hf:openai/whisper-base" if device == "cuda" else "whisper-tiny"
OUT = (
    Path("/content") if Path("/content").is_dir() else Path(tempfile.gettempdir())
) / "masr_lab09"
OUT.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 160)
print(f"device={device}  model={MODEL}  lang={LANG}  figures -> {OUT}")


def show(fig, name: str) -> None:
    """Save every figure (useful when run as a script) and display it in notebooks."""
    fig.savefig(OUT / f"{name}.png", dpi=110, bbox_inches="tight")
    if "ipykernel" in sys.modules:
        plt.show()
    else:
        plt.close(fig)


def norm(text: str) -> str:
    return normalize(text, LANG)


# %% [markdown]
# ## 1. Build a ~25 s "microphone" stream
#
# We take a few consecutive LibriSpeech utterances (from the tiny `librispeech_asr_dummy` set: one
# 9 MB parquet file, streamed from the Hub) and glue them together with 1.5 s pauses of quiet
# background noise (about -65 dBFS). Because we built the stream, we know the ground truth: where
# each utterance starts and ends and what was said. That is what lets us measure latency exactly.

# %%
if LANG == "vi":
    SPEC = datasets()["fleurs-vi"]
else:
    SPEC = DatasetSpec(
        key="librispeech-dummy",
        path="hf-internal-testing/librispeech_asr_dummy",
        config="clean",
        split="validation",
        text="text",
        lang="en",
    )

utts = []
for u in iter_dataset(SPEC, limit=12):
    if 2.0 <= u.audio.size / SR <= 15.0:  # keep each utterance well under Whisper's 30 s window
        utts.append(u)
    if sum(x.audio.size for x in utts) / SR >= 20.0:
        break

rng = np.random.default_rng(0)
NOISE_RMS = 10 ** (-65 / 20)  # -65 dBFS
LEAD_S, GAP_S, TAIL_S = 0.8, 1.5, 1.5
probe = EnergyVAD(SR)  # used only to locate where speech really starts/ends inside each clip


def quiet(seconds: float) -> np.ndarray:
    return (NOISE_RMS * rng.standard_normal(int(seconds * SR))).astype(np.float32)


pieces, truth, t = [quiet(LEAD_S)], [], LEAD_S
for k, u in enumerate(utts):
    speech = np.flatnonzero(probe.speech_frames(u.audio))
    frame_s = probe.frame_len / SR
    truth.append(
        {
            "utt": k,
            "start_s": t + speech[0] * frame_s,
            "end_s": t + (speech[-1] + 1) * frame_s,
            "dur_s": u.audio.size / SR,
            "words": len(u.text.split()),
            "text": u.text,
        }
    )
    pieces.append(u.audio.astype(np.float32))
    t += u.audio.size / SR
    tail = TAIL_S if k == len(utts) - 1 else GAP_S
    pieces.append(quiet(tail))
    t += tail

stream = np.concatenate(pieces)
truth = pd.DataFrame(truth)
REF = " ".join(truth.text)
DUR = stream.size / SR
print(f"stream: {DUR:.1f} s, {len(utts)} utterances, {len(REF.split())} reference words")
print(truth[["utt", "start_s", "end_s", "words"]].round(2).to_string(index=False))

# %%
fig, ax = plt.subplots(figsize=(13, 2.6))
tt = np.arange(stream.size) / SR
ax.plot(tt, stream, lw=0.4, color="0.3")
for _, r in truth.iterrows():
    ax.axvspan(r.start_s, r.end_s, color="tab:blue", alpha=0.12)
    ax.text(r.start_s, 0.9 * np.abs(stream).max(), f"utt {r.utt}", fontsize=8)
ax.set(
    xlabel="stream time (s)", title="The stream (blue = speech of each utterance)", xlim=(0, DUR)
)
show(fig, "01_stream")

# %% [markdown]
# **What to notice.** Real streams are mostly *not* speech: pauses, breathing, background noise.
# A streaming recognizer must decide, frame by frame, whether there is anything worth decoding and
# when an utterance is over. That is the job of the VAD and the endpointer (next section).

# %% [markdown]
# ## 2. Inside the VAD and the endpointer
#
# `EnergyVAD` cuts audio into 30 ms frames and calls a frame *speech* if its RMS level is above
# `threshold_db` (dBFS). `Endpointer` counts consecutive non-speech frames after speech; once that
# trailing silence reaches `min_silence_s` the utterance is over. We replay the stream frame by
# frame and record the endpointer's state, exactly as `StreamingSession` would see it.

# %%
vad = EnergyVAD(SR, threshold_db=-40.0)
FL = vad.frame_len
n_frames = stream.size // FL
frames = stream[: n_frames * FL].reshape(n_frames, FL).astype(np.float64)
frame_db = 20 * np.log10(np.maximum(np.sqrt((frames**2).mean(axis=1)), 1e-10))
flags = vad.speech_frames(stream)
assert np.array_equal(flags, frame_db > vad.threshold_db)  # same rule as the library
frame_t = (np.arange(n_frames) + 0.5) * FL / SR


def endpoint_trace(audio, threshold_db=-40.0, min_silence_s=0.6):
    """Replay `Endpointer` frame by frame. Returns trailing-silence trace and (start, endpoint) pairs."""
    ep = Endpointer(EnergyVAD(SR, threshold_db=threshold_db), min_silence_s=min_silence_s)
    fl = ep.vad.frame_len
    trail = np.full(audio.size // fl, np.nan)
    segs, start = [], None
    for k in range(trail.size):
        fired = ep.push(audio[k * fl : (k + 1) * fl])
        if ep.had_speech and start is None:
            start = k * fl / SR
        if ep.had_speech:
            trail[k] = ep.trailing_silence_s
        if fired:  # the session finalizes here, then resets the endpointer
            segs.append((start, (k + 1) * fl / SR))
            ep.reset()
            start = None
    return trail, segs


trail, segs = endpoint_trace(stream)
print("endpointed utterances (start -> endpoint, s):")
for s, e in segs:
    print(f"  {s:6.2f} -> {e:6.2f}")
print(f"ground truth has {len(truth)} utterances; the endpointer found {len(segs)}")

# %%
fig, axes = plt.subplots(3, 1, figsize=(13, 7), sharex=True)
axes[0].plot(tt, stream, lw=0.4, color="0.3")
for s, e in segs:
    axes[0].axvspan(s, e, color="tab:green", alpha=0.15)
axes[0].set_title(
    "waveform; green = utterance as seen by the endpointer (speech start -> endpoint)"
)
axes[1].plot(frame_t, frame_db, lw=0.8)
axes[1].axhline(vad.threshold_db, color="tab:red", ls="--", label="threshold")
axes[1].fill_between(
    frame_t, -100, 0, where=flags, color="tab:orange", alpha=0.2, label="speech frame"
)
axes[1].set(ylim=(-90, 0), ylabel="frame level (dBFS)")
axes[1].legend(loc="lower right", fontsize=8)
axes[2].plot(frame_t, trail, color="tab:purple")
axes[2].axhline(0.6, color="tab:red", ls="--", label="endpoint_silence_s = 0.6")
for _, e in segs:
    axes[2].axvline(e, color="tab:green", lw=1)
axes[2].set(ylabel="trailing silence (s)", xlabel="stream time (s)", ylim=(0, 1.6))
axes[2].legend(loc="upper right", fontsize=8)
show(fig, "02_vad_endpointer")

fig, ax = plt.subplots(figsize=(6, 3))
ax.hist(frame_db, bins=60, color="0.5")
ax.axvline(vad.threshold_db, color="tab:red", ls="--")
ax.set(
    xlabel="frame level (dBFS)", ylabel="frames", title="Frame levels are bimodal: noise vs speech"
)
show(fig, "03_db_histogram")

# %%
rows = []
for th in (-70, -60, -50, -40, -30, -20):
    _, s_ = endpoint_trace(stream, threshold_db=th)
    voiced = float((frame_db > th).mean())
    rows.append(
        {"threshold_db": th, "speech_frames_%": round(100 * voiced, 1), "utterances": len(s_)}
    )
print(pd.DataFrame(rows).to_string(index=False))

# %% [markdown]
# **What to notice.**
# - Frame levels form two clusters (our -65 dBFS noise vs speech). Any threshold between them works
#   on this clean stream; with real noise the clusters overlap and an energy VAD fails. That is why
#   production systems use a neural VAD (Silero VAD, TEN VAD, MarbleNet).
# - The endpointer may find *more* utterances than the ground truth: a pause inside a sentence that
#   lasts longer than `min_silence_s` ends the utterance early. Compare the two counts above.
# - Threshold sweep: below the noise floor (-70 dB) every frame is "speech" and the endpoint never
#   fires; a low threshold also bridges short pauses (fewer splits, later endpoints); a high threshold
#   (-20 dB) drops quiet phonemes and chops sentences into many pieces.
# - The endpoint always fires `min_silence_s` *after* speech ends: that wait is paid by every final.

# %% [markdown]
# ## 3. Stream it: StreamingSession with a simulated real-time clock
#
# We feed 100 ms chunks. To measure latency without actually sleeping, we keep a **virtual wall
# clock**: chunk *i* can only be processed once it has "arrived" (stream time), and every decode
# advances the clock by the compute time it really took. Events therefore carry two times:
# `audio_s` (how much audio had arrived) and `wall_s` (when the user would see it).
#
# `TimedBackend` wraps the model: it measures each decode and caches results by buffer content.
# Because re-decoding depends only on the buffer (not on `agreement_n`), the parameter sweep below
# reuses decodes and still charges their original compute time.

# %%
backend = load_backend(
    MODEL, device=device
)  # explicit device (else the hf engine may pick "mps" on a Mac)
backend.transcribe(utts[0].audio[: 2 * SR], language=LANG)  # warm-up (model load, CUDA kernels)


class TimedBackend:
    """Transcriber wrapper: caches by buffer content, accumulates (original) compute cost."""

    def __init__(self, inner, cache: dict):
        self.inner, self.cache = inner, cache
        self.name, self.sample_rate = f"timed-{inner.name}", inner.sample_rate
        self.cost, self.calls, self.now, self.log = 0.0, 0, 0.0, []

    def transcribe(self, audio, *, language=None):
        key = (
            audio.size,
            hashlib.sha1(np.ascontiguousarray(audio).tobytes()).hexdigest(),
            language,
        )
        if key not in self.cache:
            t0 = time.perf_counter()
            out = self.inner.transcribe(audio, language=language)
            self.cache[key] = (out, time.perf_counter() - t0)
        out, seconds = self.cache[key]
        self.cost += seconds
        self.calls += 1
        self.log.append((self.now, audio.size / self.sample_rate, seconds))
        return out


def run_stream(audio, cfg: StreamingConfig, cache: dict, chunk_s: float = 0.1):
    tb = TimedBackend(backend, cache)
    sess = StreamingSession(tb, language=LANG, config=cfg)
    step = int(chunk_s * SR)
    clock, events = 0.0, []

    def record(evs):
        for ev in evs:
            final = ev.type == "final"
            events.append(
                {
                    "type": ev.type,
                    "utt": ev.utterance,
                    "audio_s": ev.audio_end_s,
                    "wall_s": clock,
                    "committed": ev.text.split() if final else list(sess.agreement.committed),
                    "latest": ev.text.split() if final else list(sess.last_words),
                    "text": ev.text,
                }
            )

    for i in range(0, audio.size, step):
        arrived = min(i + step, audio.size) / SR
        clock = max(clock, arrived)  # cannot process audio before it arrives
        tb.now, cost0 = arrived, tb.cost
        evs = sess.push(audio[i : i + step])
        clock += tb.cost - cost0  # decoding takes (real, measured) time
        record(evs)
    cost0 = tb.cost
    evs = sess.flush()
    clock += tb.cost - cost0
    record(evs)
    return events, tb


cache: dict = {}
cfg = StreamingConfig(step_s=1.0, agreement_n=2)
events, tb = run_stream(stream, cfg, cache)
print(
    f"{len(events)} events, {tb.calls} decodes, compute {tb.cost:.1f} s for {DUR:.1f} s of audio "
    f"-> RTF {tb.cost / DUR:.2f}"
)
for e in events:
    if e["type"] == "final":
        print(f"[wall {e['wall_s']:6.2f} | audio {e['audio_s']:6.2f}]   FINAL  {e['text']}")
    else:
        unstable = e["latest"][len(common_prefix([e["committed"], e["latest"]])) :]
        print(
            f"[wall {e['wall_s']:6.2f} | audio {e['audio_s']:6.2f}] partial  "
            f"{' '.join(e['committed'])} \u00b7\u00b7 {' '.join(unstable)}"
        )

# %% [markdown]
# Reading the log: words before `··` are **committed** (two consecutive hypotheses agreed on them,
# they will not change); words after it are the **unstable** tail of the newest hypothesis.
#
# Now the timeline and the latency numbers. Definitions (lecture §2):
# - *first-partial latency* = wall time of the first event after speech starts − speech start;
# - *finalization latency* = wall time of the final − speech end (endpoint silence + last decode);
# - *commit lag* = for each committed word, commit time − time it first appeared in a hypothesis.


# %%
def latency_table(events, truth):
    ev = pd.DataFrame(events)
    rows = []
    for _, r in truth.iterrows():
        after = ev[ev.audio_s > r.start_s]
        fin = ev[(ev.type == "final") & (ev.audio_s >= r.end_s)]
        rows.append(
            {
                "utt": r.utt,
                "first_partial_s": after.wall_s.iloc[0] - r.start_s if len(after) else np.nan,
                "finalization_s": fin.wall_s.iloc[0] - r.end_s if len(fin) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def words_norm(words):
    """Compare words after normalization: punctuation/case flips are not content changes."""
    return [w for w in (norm(x) for x in words) if w]


def stability(events):
    """Rewrites of the displayed hypothesis, committed words contradicted by the final, commit lag."""
    by_utt: dict[int, list] = {}
    for e in events:
        by_utt.setdefault(e["utt"], []).append(e)
    retracted = broken = 0
    lags = []
    for evs in by_utt.values():
        prev: list[str] = []
        for e in evs:  # words of the previous display that disappeared or changed
            cur = words_norm(e["latest"])
            retracted += len(prev) - len(common_prefix([prev, cur]))
            prev = cur
        partials = [e for e in evs if e["type"] == "partial"]
        finals = [e for e in evs if e["type"] == "final"]
        if not partials:
            continue
        committed = partials[-1]["committed"]
        final_words = finals[-1]["latest"] if finals else committed
        c_n, f_n = words_norm(committed), words_norm(final_words)
        broken += len(c_n) - len(common_prefix([c_n, f_n]))
        for j in range(len(committed)):
            seen = next(
                (e["wall_s"] for e in partials if e["latest"][: j + 1] == committed[: j + 1]), None
            )
            done = next((e["wall_s"] for e in partials if len(e["committed"]) > j), None)
            if seen is not None and done is not None:
                lags.append(done - seen)
    return {
        "retracted_words": retracted,
        "broken_commits": broken,
        "commit_lag_s": float(np.mean(lags)) if lags else np.nan,
    }


def stream_wer(events):
    hyp = " ".join(e["text"] for e in events if e["type"] == "final")
    return wer(REF, hyp, norm)


lat = latency_table(events, truth)
print(lat.round(2).to_string(index=False))
print(stability(events), f"WER {stream_wer(events):.1%}")

# %%
ev = pd.DataFrame(events)
fig, axes = plt.subplots(
    2, 1, figsize=(13, 5.5), sharex=True, gridspec_kw={"height_ratios": [1, 1.4]}
)
axes[0].plot(tt, stream, lw=0.4, color="0.3")
for _, r in truth.iterrows():
    axes[0].axvspan(r.start_s, r.end_s, color="tab:blue", alpha=0.12)
axes[0].set_title("audio (blue = speech) and the events a user would see, on the wall clock")
part, fin = ev[ev.type == "partial"], ev[ev.type == "final"]
axes[1].scatter(part.wall_s, part.utt, marker="|", s=200, color="0.5", label="partial")
axes[1].scatter(fin.wall_s, fin.utt, marker="*", s=160, color="tab:green", label="final", zorder=3)
for _, r in truth.iterrows():
    axes[1].axvline(r.end_s, color="tab:blue", ls=":", lw=1)
for _, f in fin.iterrows():
    axes[1].annotate(
        f.text[:38] + ("…" if len(f.text) > 38 else ""),
        (f.wall_s, f.utt),
        xytext=(4, 6),
        textcoords="offset points",
        fontsize=7,
    )
axes[1].set(
    xlabel="wall-clock time (s)",
    ylabel="session utterance",
    xlim=(0, max(DUR, ev.wall_s.max()) + 1),
    yticks=sorted(ev.utt.unique()),
)
axes[1].legend(loc="lower right", fontsize=8)
show(fig, "04_timeline")

# %% [markdown]
# **What to notice.**
# - Finals arrive `endpoint_silence_s` (0.6 s) plus a 100 ms chunk plus one decode after speech
#   ends (dotted lines). Shortening the endpoint silence is the cheapest latency win and the
#   quickest way to cut people off mid-sentence.
# - Partials appear about once per `step_s`. With `agreement_n = 2` a word is committed only after
#   it survived two decodes, so the stable text trails the audio by roughly `n × step_s`.
# - Compare the final text with the reference: re-decoding the full utterance at the end means the
#   final accuracy is close to the offline model's; streaming costs latency and compute, not WER.

# %% [markdown]
# ## 4. Sweep `step_s` × `agreement_n`: latency vs flicker vs WER vs compute
#
# Metrics per configuration:
# `first_partial_s`, `finalization_s` (means over utterances), `commit_lag_s`,
# `retracted_words` (flicker of a UI that shows the full newest hypothesis), `broken_commits`
# (committed words that the final contradicted), `wer` of the finals, decodes and RTF.

# %%
STEPS, NS = (0.5, 1.0, 2.0), (1, 2, 3)
rows = []
for step in STEPS:
    for n in NS:
        evs, tbk = run_stream(stream, StreamingConfig(step_s=step, agreement_n=n), cache)
        lt = latency_table(evs, truth)
        rows.append(
            {
                "step_s": step,
                "agreement_n": n,
                "first_partial_s": lt.first_partial_s.mean(),
                "finalization_s": lt.finalization_s.mean(),
                **stability(evs),
                "wer": stream_wer(evs),
                "decodes": tbk.calls,
                "rtf": tbk.cost / DUR,
            }
        )
sweep = pd.DataFrame(rows)
print(sweep.round(3).to_string(index=False))
print(f"distinct decodes actually computed: {len(cache)}")

# %%
fig, axes = plt.subplots(1, 4, figsize=(16, 3.4))
for n, g in sweep.groupby("agreement_n"):
    axes[0].plot(g.step_s, g.commit_lag_s, "o-", label=f"n={n}")
    axes[1].plot(g.step_s, g.broken_commits, "o-", label=f"n={n}")
    axes[2].plot(g.step_s, g.wer * 100, "o-", label=f"n={n}")
g = sweep.groupby("step_s").first().reset_index()
axes[1].plot(g.step_s, g.retracted_words, "k--", label="display rewrites (any n)")
axes[3].plot(g.step_s, g.rtf, "o-", color="tab:red")
axes[0].set(title="commit lag (s)", xlabel="step_s")
axes[1].set(title="flicker: broken commits (solid), rewrites (dashed)", xlabel="step_s")
axes[2].set(title="WER of finals (%)", xlabel="step_s")
axes[3].set(title="RTF (compute / audio)", xlabel="step_s")
for a in axes[:3]:
    a.legend(fontsize=7)
show(fig, "05_sweep")

# %% [markdown]
# **What to notice** (your exact numbers will differ by machine and model).
# - `commit_lag_s` grows with both `step_s` and `n`: stability is paid for in delay.
# - `broken_commits` (committed words the final contradicts, compared after normalization) is
#   noisy on a 25 s stream, but two effects show up. Agreement is evidence only if the hypotheses
#   saw different audio: at `step_s = 0.5` two consecutive decodes hear almost the same thing and
#   can agree on the same mistake. A longer agreement horizon, about `(n - 1) × step_s` seconds,
#   breaks fewer commits. And `n = 1` commits everything at once but then *stalls* at the first
#   contradiction (nothing new is committed until hypotheses match again), which hides errors in
#   a low count of committed words.
# - Display rewrites do not depend on `n` (the hypotheses are the same); a UI that shows only
#   committed text never flickers but lags; showing the unstable tail in grey is the usual compromise.
# - WER barely moves: the final is a full re-decode. RTF scales like `1 / step_s`: halving the step
#   doubles the compute. On a server that RTF is multiplied by the number of concurrent streams.
# - Exact-string agreement is fragile: `"Quilter"` vs `"Quilter,"` disagree. Exercise 4 in the
#   lecture asks you to compare normalized words instead.

# %% [markdown]
# ## 5. Why cache-aware encoders don't recompute the past
#
# Re-decoding pays for the *whole* buffer on every step (and Whisper pads every call to a 30 s
# window). A chunked encoder trained with `chunk_attention_mask` + causal convolutions has a
# property we can verify numerically: **outputs for completed chunks never change when more audio
# arrives**. So at inference we can keep them (plus each layer's keys/values and convolution state)
# in a cache and only process the new chunk: O(new audio) per step.

# %%
fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
for ax, left in zip(axes, (-1, 1), strict=True):
    ax.imshow(~chunk_attention_mask(16, chunk=4, left_chunks=left), cmap="Blues")
    ax.set(title=f"chunk=4, left_chunks={left}", xlabel="key frame", ylabel="query frame")
show(fig, "06_chunk_masks")

# %%
torch.manual_seed(0)
feats = log_mel(torch.from_numpy(stream)).T  # (frames, 80), 10 ms hop, computed ONCE on the stream
feats = (feats - feats.mean(0)) / (feats.std(0) + 1e-5)
CHUNK = 8  # output frames (40 ms each after 4x subsampling) -> 320 ms chunks

models_ = {}
for name, chunk in (("full context", None), (f"chunked ({CHUNK} x 40 ms)", CHUNK)):
    torch.manual_seed(0)
    models_[name] = ConformerCTC(
        vocab_size=32, chunk_size=chunk
    ).eval()  # random weights: we test structure

rows = []
with torch.no_grad():
    x_full = feats[None]
    for name, m in models_.items():
        y_full, _ = m(x_full, torch.tensor([x_full.shape[1]]))
        for sec in (5, 10, 15, 20):
            t_in = int(sec * 100)
            y_pre, _ = m(x_full[:, :t_in], torch.tensor([t_in]))
            done = (y_pre.shape[1] // CHUNK) * CHUNK  # frames that belong to completed chunks
            diff = (y_full[0, :done] - y_pre[0, :done]).abs().max().item()
            rows.append(
                {"model": name, "prefix_s": sec, "compared_frames": done, "max_abs_diff": diff}
            )
print(pd.DataFrame(rows).to_string(index=False))

# %% [markdown]
# The chunked model's past outputs are identical (differences at float rounding level) whether or
# not the future exists; the full-context model's past outputs change as soon as more audio arrives.
# Note that we computed the log-mels *once* and sliced them: `torch.stft(center=True)` reflect-pads
# the end of the signal, so recomputing features on a prefix changes its last frames. Real streaming
# front-ends compute features incrementally for exactly this reason.
#
# Finally, the compute bill: audio seconds pushed through an encoder as the stream advances.

# %%
calls = np.array(
    tb.log
)  # (stream time of the call, buffer seconds, compute seconds) from section 3
order = np.argsort(calls[:, 0])
t_call, buf_s = calls[order, 0], calls[order, 1]
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.step(
    t_call,
    np.cumsum(np.full_like(buf_s, 30.0)),
    where="post",
    label="Whisper re-decode (30 s window per call)",
)
ax.step(
    t_call,
    np.cumsum(buf_s),
    where="post",
    label="re-decode, model without padding (whole buffer per call)",
)
ax.plot([0.1, DUR], [0.1, DUR], label="cache-aware chunked encoder (each frame once)")
ax.set(xlabel="stream time (s)", ylabel="audio seconds encoded (cumulative)", yscale="log")
ax.legend(fontsize=8)
show(fig, "07_compute")
print(
    f"encoder work per second of audio: Whisper re-decode {30 * len(buf_s) / DUR:.0f}x, "
    f"growing buffer {buf_s.sum() / DUR:.1f}x, cache-aware 1x"
)

# %% [markdown]
# **What to notice.** Re-decoding is simple and works with any model, but its cost grows with the
# step rate and the utterance length; a cache-aware encoder does each frame once and its latency is
# bounded by the chunk size (plus any look-ahead), not by `n × step_s`. The price is training a
# model with the chunk mask (Exercise 3 in the lecture asks you to implement the cache).

# %% [markdown]
# ## Exercises
# See [Lecture 09 · Exercises](https://github.com/tuandung222/modern-asr-lectures-winter-2026/blob/main/course/09_streaming/README.md#8-exercises):
# endpoint-silence sweep, real-time replay, normalized agreement, a KV cache for `ConformerCTC`,
# and a Vietnamese run (`LANG = "vi"` at the top of this notebook).
