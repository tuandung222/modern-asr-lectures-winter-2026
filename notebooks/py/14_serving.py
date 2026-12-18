# %% [markdown]
# # Lecture 14 · Serving: offline batch & online streaming: lab
# We serve `whisper-tiny` with the course server (`modern_asr.serve.app.create_app`) and exercise it
# three ways: in-process with FastAPI's `TestClient` (REST `json` / `text` / `verbose_json` and the
# `/v1/stream` WebSocket), then over real HTTP by running uvicorn in a background thread and calling
# it with `httpx`, the `openai` SDK and a `websockets` client. Then we measure latency under
# concurrency (and see the per-model lock at work), sketch a micro-batcher and an offline batch job,
# add a toy gateway (API key + rate limit + PII-safe access log), and shut everything down cleanly.
# Runs on CPU in a few minutes; a GPU is used automatically if present.
#
# [Lecture text](https://github.com/tuandung222/modern-asr-lectures-winter-2026/blob/main/course/14_serving/README.md)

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
            "modern-asr[hf,serve] @ git+https://github.com/tuandung222/modern-asr-lectures-winter-2026",
        ],
        check=True,
    )
for module, package in (
    ("fastapi", "fastapi"),
    ("uvicorn", "uvicorn[standard]"),
    ("multipart", "python-multipart"),
    ("websockets", "websockets"),
    ("openai", "openai"),
):
    if importlib.util.find_spec(module) is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", package], check=True)

# %%
import concurrent.futures as cf
import json
import queue
import socket
import tempfile
import threading
import time
from pathlib import Path

import httpx
import numpy as np
import torch
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from modern_asr.audio.io import float_to_pcm16, to_wav_bytes
from modern_asr.bench.runner import iter_dataset
from modern_asr.metrics import wer
from modern_asr.registry import datasets
from modern_asr.serve.app import create_app
from modern_asr.text import normalize_en

device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device)

# %% [markdown]
# ## 1. Test audio
# A few LibriSpeech test-clean utterances (English, where whisper-tiny is decent) and two FLEURS-vi
# utterances, streamed from the Hub and encoded as 16-bit WAV, exactly what a client would upload.
# The first rows of the registry's LibriSpeech mirror are long (around 30 s), which is handy: the
# streaming demo will show how the session cuts an utterance that runs past `max_utterance_s`.

# %%
en = list(iter_dataset(datasets()["librispeech-test-clean"], limit=8))
vi = list(iter_dataset(datasets()["fleurs-vi"], limit=2))
for u in en + vi:
    print(f"{u.audio.size / 16_000:5.1f}s | {u.text[:70]}")

# one full utterance for REST + streaming; a 5 s slice for load tests (its text does not matter there)
stream_utt = min(en, key=lambda u: abs(u.audio.size / 16_000 - 15))
short_audio = en[0].audio[: 5 * 16_000]
wav = to_wav_bytes(stream_utt.audio)
short_wav = to_wav_bytes(short_audio)
print(
    f"streaming clip {stream_utt.audio.size / 16_000:.1f}s, load-test clip {short_audio.size / 16_000:.1f}s"
)

# %% [markdown]
# ## 2. The app, plus a PII-safe access log
# `create_app("whisper-tiny")` builds the FastAPI app; the backend is loaded lazily on the first
# request and cached in `app.state.pool`. Before the first request we add an HTTP middleware that logs
# **metadata only** (method, path, status, latency, request size): never the audio and never the
# transcript, which are personal data in most products.

# %%
app = create_app("whisper-tiny")
ACCESS_LOG = []


@app.middleware("http")
async def access_log(request, call_next):
    t = time.perf_counter()
    response = await call_next(request)
    ACCESS_LOG.append(
        {
            "method": request.method,
            "path": request.url.path,
            "status": response.status_code,
            "ms": round(1000 * (time.perf_counter() - t), 1),
            "bytes_in": int(request.headers.get("content-length") or 0),
        }
    )
    return response


client = TestClient(app)
print(client.get("/health").json())
print([m["id"] for m in client.get("/v1/models").json()["data"]][:6], "...")

# %% [markdown]
# ## 3. REST: the OpenAI-compatible endpoint, three response formats
# `POST /v1/audio/transcriptions` takes a multipart form: `file`, optional `model`, `language`,
# `response_format` (`json`, `text`, `verbose_json`). The first call also loads the model.

# %%
files = {"file": ("utt.wav", wav, "audio/wav")}
t = time.perf_counter()
r = client.post("/v1/audio/transcriptions", files=files, data={"language": "en"})
print(f"first call (includes model load): {time.perf_counter() - t:.1f}s  status {r.status_code}")
print("json        ->", r.json())

r = client.post(
    "/v1/audio/transcriptions", files=files, data={"language": "en", "response_format": "text"}
)
print("text        ->", r.headers["content-type"], "|", r.text[:80])

r = client.post(
    "/v1/audio/transcriptions",
    files=files,
    data={"language": "en", "response_format": "verbose_json"},
)
v = r.json()
print(
    "verbose_json-> duration",
    v["duration"],
    "language",
    v["language"],
    "segments",
    len(v["segments"]),
)

r = client.post(
    "/v1/audio/transcriptions",
    files={"file": ("vi.wav", to_wav_bytes(vi[0].audio), "audio/wav")},
    data={"language": "vi"},
)
print("vietnamese  ->", r.json()["text"])
print("reference   ->", vi[0].text)

r = client.post("/v1/audio/transcriptions", files={"file": ("bad.wav", b"not audio", "audio/wav")})
print("garbage upload ->", r.status_code, r.json()["detail"][:60])

ref = stream_utt.text
offline_text = client.post("/v1/audio/transcriptions", files=files, data={"language": "en"}).json()[
    "text"
]
print(f"WER on the streaming clip, offline decode: {wer(ref, offline_text, normalize_en):.1%}")

# %% [markdown]
# **What to notice:** `verbose_json` returns `duration` computed from the decoded audio, so a client
# can check the server heard what it sent. Undecodable input is a `400`, not a crash.

# %% [markdown]
# ## 4. WebSocket streaming with `TestClient`
# Protocol (`/v1/stream?model=...&language=...`): the client sends binary frames of 16 kHz mono
# little-endian PCM16, any size, then the text frame `{"type": "stop"}`. The server answers with JSON
# events `{"type": "partial"|"final", "text", "committed", "unstable", "utterance", "audio_end_s"}`
# and closes after the stop. We send 100 ms chunks followed by one second of silence (which lets the
# endpointer emit a `final`).

# %%
CHUNK = 1_600  # 100 ms at 16 kHz
audio = np.concatenate([stream_utt.audio, np.zeros(16_000, np.float32)])
events = []
with client.websocket_connect("/v1/stream?language=en") as ws:
    for i in range(0, audio.size, CHUNK):
        ws.send_bytes(float_to_pcm16(audio[i : i + CHUNK]))
    ws.send_text(json.dumps({"type": "stop"}))
    try:
        while True:
            events.append(ws.receive_json())
    except WebSocketDisconnect:
        pass
for ev in events:
    print(
        f"{ev['type']:>7} @{ev['audio_end_s']:5.1f}s  committed='{ev['committed'][:40]}'  unstable='{ev['unstable'][:30]}'"
    )

# %% [markdown]
# **What to notice:**
# - Partials arrive about once per second of audio (`StreamingConfig.step_s = 1.0`); the committed
#   prefix only grows (LocalAgreement, lecture 09) while the unstable tail may change.
# - A `final` comes when ~0.6 s of silence follows speech, **or** when the utterance reaches
#   `max_utterance_s = 25` s (Whisper's window is 30 s): a long sentence is then cut mid-way and the
#   next words start a new utterance.
# - LocalAgreement compares words exactly, punctuation included. When Whisper re-punctuates
#   ("Surrell," → "Surrell") the newest hypothesis no longer starts with the committed words, and the
#   partial's unstable part is the *whole* new hypothesis, so the displayed text can repeat itself until
#   the final arrives. Comparing normalized words is a classic fix (see the lecture exercises).
# - We pushed audio faster than real time, so this shows the protocol, not latency; section 6 streams
#   in real time.

# %% [markdown]
# ## 5. A real server: uvicorn in a background thread
# We bind to `127.0.0.1` on a free port. `uvicorn.Server.run()` runs its own event loop inside the
# thread; we poll `server.started` and later set `server.should_exit = True` to stop it.

# %%
import uvicorn


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


port = free_port()
server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
server_thread = threading.Thread(target=server.run, daemon=True)
server_thread.start()
deadline = time.time() + 30
while not server.started and time.time() < deadline:
    time.sleep(0.05)
BASE = f"http://127.0.0.1:{port}"
print("server started:", server.started, BASE)

http = httpx.Client(base_url=BASE, timeout=120)
print(http.get("/health").json())
r = http.post(
    "/v1/audio/transcriptions",
    files={"file": ("utt.wav", wav, "audio/wav")},
    data={"language": "en"},
)
print("httpx ->", r.status_code, r.json()["text"][:80])

# %% [markdown]
# ### 5.1 The official `openai` SDK works unchanged
# Point `base_url` at our server. The SDK requires *some* API key string; our server ignores it
# (the gateway in section 9 shows where a real check would go).

# %%
try:
    from openai import OpenAI

    oai = OpenAI(base_url=f"{BASE}/v1", api_key="local-no-auth")
    tr = oai.audio.transcriptions.create(
        model="whisper-tiny", file=("utt.wav", wav, "audio/wav"), language="en"
    )
    print("openai SDK ->", tr.text[:80])
except Exception as e:  # SDK missing or API drift: the rest of the lab does not depend on it
    print(f"openai SDK call skipped: {type(e).__name__}: {e}")

# %% [markdown]
# ## 6. Real-time streaming over a real socket
# Like `masr stream-file`: one task sends 100 ms chunks every 100 ms (a microphone), another reads
# events and records the **lag** = wall-clock time since start − the stream time the event refers to.

# %%
import asyncio

import websockets


async def stream_realtime(url, samples):
    events, lags = [], []
    t0 = time.perf_counter()
    async with websockets.connect(url, max_size=None) as ws:

        async def reader():
            async for msg in ws:  # ends when the server closes the connection
                ev = json.loads(msg)
                events.append(ev)
                lags.append(time.perf_counter() - t0 - ev["audio_end_s"])

        task = asyncio.create_task(reader())
        for i in range(0, samples.size, CHUNK):
            await ws.send(float_to_pcm16(samples[i : i + CHUNK]))
            await asyncio.sleep(CHUNK / 16_000)  # real time
        await ws.send(json.dumps({"type": "stop"}))
        await task
    return events, lags


# Jupyter already runs an event loop in the main thread, so run ours in a worker thread.
with cf.ThreadPoolExecutor(1) as ex:
    events, lags = ex.submit(
        asyncio.run, stream_realtime(f"ws://127.0.0.1:{port}/v1/stream?language=en", audio)
    ).result()

for ev, lag in zip(events, lags):
    print(f"{ev['type']:>7} +{lag:5.2f}s lag | {ev['text'][:70]}")
finals = [e["text"] for e in events if e["type"] == "final"]
print(f"streaming WER vs reference: {wer(ref, ' '.join(finals), normalize_en):.1%}")

# %% [markdown]
# **What to notice:** lag per partial ≈ decode time of the growing buffer, so it grows with
# utterance length (the session re-decodes everything since the last endpoint). That is the price of
# making an offline model stream; natively streaming models (lecture 09) avoid it.

# %% [markdown]
# ## 7. Concurrency: what the per-model lock does to latency
# The server runs each transcription in a thread pool, but `BackendPool` holds **one lock per model**
# (most engines are not thread-safe). So N simultaneous requests queue behind each other: p50
# latency grows roughly linearly with concurrency while throughput stays flat.


# %%
def one_request(_):
    t = time.perf_counter()
    r = http.post(
        "/v1/audio/transcriptions",
        files={"file": ("s.wav", short_wav, "audio/wav")},
        data={"language": "en"},
    )
    r.raise_for_status()
    return time.perf_counter() - t


one_request(0)  # warm-up
rows = []
for conc in (1, 4, 8):
    n = max(8, 2 * conc)
    t = time.perf_counter()
    with cf.ThreadPoolExecutor(conc) as ex:
        lat = list(ex.map(one_request, range(n)))
    wall = time.perf_counter() - t
    rows.append((conc, np.percentile(lat, 50), np.percentile(lat, 95), n / wall))
print(f"{'clients':>7}{'p50 s':>8}{'p95 s':>8}{'req/s':>8}")
for conc, p50, p95, rps in rows:
    print(f"{conc:>7}{p50:8.2f}{p95:8.2f}{rps:8.2f}")

try:
    import matplotlib.pyplot as plt

    plt.figure(figsize=(5, 3))
    plt.plot([r[0] for r in rows], [r[1] for r in rows], "o-", label="p50")
    plt.plot([r[0] for r in rows], [r[2] for r in rows], "s--", label="p95")
    plt.xlabel("concurrent clients")
    plt.ylabel("latency (s)")
    plt.legend()
    plt.title("one lock per model: latency grows, throughput does not")
    plt.tight_layout()
    plt.show()
except ImportError:
    pass

# %% [markdown]
# **What to notice:** compare `req/s` across rows: if it barely moves, the server is
# compute-serialized and extra clients only add queueing delay. The fix is not "more threads" but
# batching (next section) or more model replicas.

# %% [markdown]
# ## 8. A micro-batching sketch (in-process)
# Collect requests for up to `max_wait_s` (20 ms) or `max_batch` items, run **one** batched Whisper
# `generate`, and hand each caller its result through a `Future`. We reuse the model the server
# already loaded (`app.state.pool`) and take its lock so we never run concurrently with the server.

# %%
backend, model_lock = app.state.pool.get("whisper-tiny")
pipe = backend.pipe  # the transformers ASR pipeline inside HFTranscriber


def batched_transcribe(audios, language="en"):
    feats = pipe.feature_extractor(
        list(audios), sampling_rate=16_000, return_tensors="pt"
    ).input_features
    feats = feats.to(pipe.model.device, pipe.model.dtype)
    with model_lock, torch.no_grad():
        ids = pipe.model.generate(input_features=feats, language=language, task="transcribe")
    return [pipe.tokenizer.decode(x, skip_special_tokens=True).strip() for x in ids]


class MicroBatcher:
    def __init__(self, fn, max_batch=8, max_wait_s=0.02):
        self.fn, self.max_batch, self.max_wait_s = fn, max_batch, max_wait_s
        self.q = queue.Queue()
        self.batch_sizes = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def submit(self, audio):
        fut = cf.Future()
        self.q.put((audio, fut))
        return fut

    def _loop(self):
        while not self._stop.is_set():
            try:
                batch = [self.q.get(timeout=0.1)]
            except queue.Empty:
                continue
            deadline = time.monotonic() + self.max_wait_s
            while len(batch) < self.max_batch:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    batch.append(self.q.get(timeout=remaining))
                except queue.Empty:
                    break
            self.batch_sizes.append(len(batch))
            try:
                for (_, fut), text in zip(batch, self.fn([a for a, _ in batch])):
                    fut.set_result(text)
            except Exception as e:
                for _, fut in batch:
                    fut.set_exception(e)

    def close(self):
        self._stop.set()
        self._thread.join(timeout=5)


N_REQ = 16
clips = [en[i % len(en)].audio for i in range(N_REQ)]


def serial_one(a):  # what the server does today: one request at a time under the lock
    t = time.perf_counter()
    with model_lock:
        backend.transcribe(a, language="en")
    return time.perf_counter() - t


t = time.perf_counter()
with cf.ThreadPoolExecutor(N_REQ) as ex:
    serial_lat = list(ex.map(serial_one, clips))
serial_wall = time.perf_counter() - t

batcher = MicroBatcher(batched_transcribe, max_batch=8, max_wait_s=0.02)


def batched_one(a):
    t = time.perf_counter()
    batcher.submit(a).result()
    return time.perf_counter() - t


t = time.perf_counter()
with cf.ThreadPoolExecutor(N_REQ) as ex:
    batched_lat = list(ex.map(batched_one, clips))
batched_wall = time.perf_counter() - t
batcher.close()

print(f"{N_REQ} simultaneous requests")
print(
    f"  lock only : wall {serial_wall:6.2f}s  p50 {np.median(serial_lat):5.2f}s  p95 {np.percentile(serial_lat, 95):5.2f}s"
)
print(
    f"  batched   : wall {batched_wall:6.2f}s  p50 {np.median(batched_lat):5.2f}s  p95 {np.percentile(batched_lat, 95):5.2f}s"
    f"  batch sizes {batcher.batch_sizes}"
)

# %% [markdown]
# **What to notice:** Whisper pads every input to 30 s, so a batch of 8 costs far less than 8
# separate calls on a GPU; on a CPU the gain is smaller. The batched decode is greedy and returns all
# results when the *longest* transcript finishes, which is why production engines (vLLM, Triton)
# use continuous batching instead of this static batch.

# %% [markdown]
# ## 9. Offline batch: sort by duration, batch, write JSONL
# Throughput jobs do not need the server at all: sort by length (less padding for models that do not
# pad to a fixed window), batch, and write one JSON line per file so a crashed job can resume.
# `batched_transcribe` is short-form Whisper: inputs longer than 30 s are truncated by the feature
# extractor, so a real job first segments long files with a VAD (lecture 10).

# %%
out_path = Path(tempfile.mkdtemp()) / "transcripts.jsonl"
jobs = sorted(en, key=lambda u: u.audio.size)
t = time.perf_counter()
with out_path.open("w", encoding="utf-8") as f:
    for i in range(0, len(jobs), 4):
        batch = jobs[i : i + 4]
        for u, text in zip(batch, batched_transcribe([u.audio for u in batch])):
            f.write(
                json.dumps(
                    {"id": u.id, "seconds": u.audio.size / 16_000, "text": text}, ensure_ascii=False
                )
                + "\n"
            )
secs = sum(u.audio.size for u in jobs) / 16_000
print(f"{len(jobs)} files, {secs:.0f}s audio in {time.perf_counter() - t:.1f}s -> {out_path}")
print(out_path.read_text(encoding="utf-8").splitlines()[0][:120])

# %% [markdown]
# ## 10. A toy gateway: API key, rate limit, PII-safe logs
# Production puts auth and rate limiting in a gateway (or middleware) in front of the model server.
# We demo both on a second app that uses the `dummy` backend (no model, instant). Note that FastAPI
# HTTP middleware does **not** see WebSocket connections: the stream endpoint needs its own check.

# %%
from fastapi.responses import JSONResponse

from modern_asr.backends.engines import DummyTranscriber

DEMO_KEY = "course-demo-key"  # a placeholder, not a secret
gated = create_app("dummy", preloaded={"dummy": DummyTranscriber(text="xin chào")})
bucket = {"tokens": 3.0, "t": time.monotonic()}  # capacity 3, refill 1 token/s


@gated.middleware("http")
async def gateway(request, call_next):
    if request.url.path.startswith("/v1/"):
        if request.headers.get("authorization") != f"Bearer {DEMO_KEY}":
            return JSONResponse({"error": "missing or invalid API key"}, status_code=401)
        now = time.monotonic()
        bucket["tokens"] = min(3.0, bucket["tokens"] + (now - bucket["t"]))
        bucket["t"] = now
        if bucket["tokens"] < 1:
            return JSONResponse(
                {"error": "rate limit exceeded"}, status_code=429, headers={"Retry-After": "1"}
            )
        bucket["tokens"] -= 1
    return await call_next(request)


gc_client = TestClient(gated)
form = {"file": ("a.wav", short_wav, "audio/wav")}
print("no key      ->", gc_client.post("/v1/audio/transcriptions", files=form).status_code)
auth = {"Authorization": f"Bearer {DEMO_KEY}"}
print(
    "burst of 5  ->",
    [
        gc_client.post("/v1/audio/transcriptions", files=form, headers=auth).status_code
        for _ in range(5)
    ],
)
time.sleep(1.1)
print(
    "after 1.1 s ->",
    gc_client.post("/v1/audio/transcriptions", files=form, headers=auth).status_code,
)

print("\naccess log of the main app (metadata only, no audio, no text):")
for entry in ACCESS_LOG[-5:]:
    print(" ", entry)

# %% [markdown]
# **What to notice:** the access log is enough to debug latency and errors without storing a single
# word a user said. The WebSocket requests from sections 4 and 6 are missing from it, for the same
# reason the gateway would not protect them.

# %% [markdown]
# ## 11. Shut down cleanly

# %%
http.close()
server.should_exit = True
server_thread.join(timeout=15)
print("server thread alive:", server_thread.is_alive())

# %% [markdown]
# ## Exercises
# See [the lecture](https://github.com/tuandung222/modern-asr-lectures-winter-2026/blob/main/course/14_serving/README.md#11-exercises):
# load-test to 32 clients, wire the micro-batcher into the REST endpoint, protect the WebSocket, and
# compare against vLLM serving Whisper.
