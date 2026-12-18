# Lecture 14 · Serving: offline batch & online streaming 🧪

> **Level** intermediate · **Time** ~2.5 h (reading + lab) ·
> **Prerequisites** Lecture 09, 11 (13 helps) · **Runtime** CPU (GPU used if present) · _Last updated: 2026-12-18 23:20 (GMT+7)_

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tuandung222/modern-asr-lectures-winter-2026/blob/main/notebooks/14_serving.ipynb)

**Code:** [`serve/app.py`](../../src/modern_asr/serve/app.py) ·
[`streaming/session.py`](../../src/modern_asr/streaming/session.py) · **Tests:** [`tests/test_serve.py`](../../tests/test_serve.py) ·
**Image:** [`docker/Dockerfile`](../../docker/Dockerfile)

## Learning objectives
- **Distinguish** offline (throughput) from online (latency) serving and pick the right metrics for each.
- **Use** the OpenAI-compatible transcription API and the WebSocket streaming protocol of `masr serve`.
- **Explain** how the per-model lock turns concurrency into queueing, and quantify it.
- **Implement** a micro-batcher and compare it with the lock-only server.
- **Design** the gateway around a model server: auth, rate limits, PII-safe logging.
- **Package** the server in Docker and know what changes for GPUs.

## 1. Motivation
Lectures 04-13 produced a model that is accurate (12) and cheap (13). Users never see a model; they
see a service. Two very different services are built from the same model:

- **Offline / batch**: "transcribe these 2,000 hours of call recordings by Monday". Nobody waits on
  a single file; the goal is **throughput** (audio hours per GPU-hour, cost per hour of audio).
- **Online**: a voice agent, live captions, a dictation box. A person is waiting; the goal is
  **latency** (time to first partial, time to final after the speaker stops) at an acceptable cost.

This lecture builds both on top of the repo's `Transcriber` interface, measures where the simple
design breaks, and points at the production engines that fix it.

## 2. Offline batch vs online serving
| | Offline batch | Online REST (file in, text out) | Online streaming |
|---|---|---|---|
| Unit of work | a job of many files | one request | one session (audio arrives over time) |
| Main metric | RTFx, cost per audio hour | p50 / p95 / p99 request latency | first-partial latency, final latency, partial stability |
| Batching | large, sorted by length | dynamic (wait a few ms to fill a batch) | across sessions, per decoding step |
| Failure handling | resume from a manifest | client retries | reconnect + resend the unacknowledged tail |
| Typical stack | job queue + workers, JSONL out | HTTP API + batching engine | WebSocket/gRPC + streaming engine |

**Offline recipe.** Sort files by duration (less padding for models without a fixed window), batch,
run on the GPU, write one JSON line per file so a crashed job can resume; for > 100 h, put file
shards on a job queue and run one worker per GPU. Engines with large-batch support win: vLLM for
speech-LLMs and Whisper, NeMo `transcribe` with large batches (Parakeet RTFx in the thousands on the
Open ASR Leaderboard), CTranslate2 batched pipelines.

**Little's law** ties the online quantities together: in steady state, requests in the system
$L$ = arrival rate $\lambda$ × time in the system $W$. If a server can complete $\mu$ requests per
second and you send $\lambda \to \mu$, $W$ grows without bound: latency explodes not gradually but
as utilization approaches 1. Capacity planning means keeping $\lambda/\mu$ comfortably below 1 at
the p95 you promised.

## 3. The OpenAI-compatible REST API
`masr serve` exposes `POST /v1/audio/transcriptions` with the same multipart shape as OpenAI's API:
`file`, optional `model`, `language`, `response_format` (`json`, `text`, `verbose_json`). Because
the shape is standard, the official `openai` SDK, the repo's `remote` backend, vLLM clients and many
tools work unchanged; only `base_url` changes.

### Code walkthrough: the endpoint
```python
# src/modern_asr/serve/app.py
@app.post("/v1/audio/transcriptions")
async def transcriptions(
    file: UploadFile = File(...),
    model: str | None = Form(None),
    language: str | None = Form(None),
    response_format: str = Form("json"),
):
    try:
        audio = load_audio(await file.read())
    except Exception as e:
        raise HTTPException(400, f"cannot decode audio: {e}") from e
    out = await run_in_threadpool(pool.transcribe, model, audio, language)
    if response_format == "text":
        return PlainTextResponse(out.text)
```
- `load_audio` (lecture 01) decodes any container to 16 kHz mono float32; undecodable input becomes a
  `400`, not a crash.
- The handler is `async`, but inference is blocking PyTorch code, so it runs in a worker thread via
  `run_in_threadpool`. The event loop stays free to accept uploads and serve `/health` while a model
  is busy. (Starlette's thread pool comes from anyio, whose default limit is 40 threads.)
- `verbose_json` adds `duration` (audio seconds the server decoded) and `segments` with timestamps.

```bash
masr serve -m whisper-large-v3-turbo --port 8000
curl -F file=@talk.wav -F language=vi http://127.0.0.1:8000/v1/audio/transcriptions
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="unused")
print(
    client.audio.transcriptions.create(
        model="whisper-large-v3-turbo", file=open("talk.wav", "rb"), language="vi"
    ).text
)
```

## 4. The WebSocket streaming protocol
`WS /v1/stream?model=...&language=...`:

| Direction | Frame | Content |
|---|---|---|
| client → server | binary | 16 kHz mono PCM16 little-endian samples, any chunk size |
| client → server | text | `{"type": "stop"}`: end of stream, flush and close |
| server → client | text (JSON) | `{"type": "partial" \| "final", "text", "committed", "unstable", "utterance", "audio_end_s"}` |

```mermaid
sequenceDiagram
  participant C as Client (mic)
  participant S as /v1/stream
  participant M as StreamingSession + model
  C->>S: PCM16 100 ms
  S->>M: push(samples)
  M-->>S: [] (no decode yet)
  C->>S: PCM16 ... (1 s of audio)
  S->>M: push(samples)
  M-->>S: partial (committed + unstable)
  S-->>C: {"type":"partial",...}
  C->>S: PCM16 (silence ≥ 0.6 s)
  M-->>S: final
  S-->>C: {"type":"final",...}
  C->>S: {"type":"stop"}
  S->>M: flush()
  S-->>C: remaining finals, then close
```

PCM16 is what browsers and microphones produce cheaply; 16 kHz × 2 bytes = 32 kB/s per stream, small
enough that bandwidth is never the bottleneck. `audio_end_s` lets the client compute **lag** =
wall-clock time since start − stream time of the event (what `masr stream-file` prints).

### Code walkthrough: the stream handler and the session
```python
# src/modern_asr/serve/app.py
session = StreamingSession(backend, language=language)


def push(samples):
    with lock:
        return session.push(samples)


...
if msg.get("bytes") is not None:
    events = await run_in_threadpool(push, pcm16_to_float(msg["bytes"]))
elif msg.get("text") is not None and json.loads(msg["text"]).get("type") == "stop":
    for ev in await run_in_threadpool(flush):
        await ws.send_json(dataclasses.asdict(ev))
    await ws.close()
    return
```
- One `StreamingSession` per connection (its buffers are per-user state), but the **model and its
  lock are shared** with every other connection and with REST requests.
- `pcm16_to_float` divides by 32768: the client must send little-endian signed 16-bit samples.

```python
# src/modern_asr/streaming/session.py  (StreamingSession.push)
if not self.endpointer.had_speech:  # only silence so far: keep a short pre-roll, no compute
    keep = int(0.3 * self.sr)
    self.buffer = self.buffer[-keep:]
    self.since_decode = 0
    return []
if endpoint or self.buffer.size >= self.config.max_utterance_s * self.sr:
    return self._final()
if self.since_decode >= self.config.step_s * self.sr:
    self.agreement.update(self._decode())
```
- Silence costs nothing: no decode until the VAD hears speech (lecture 09).
- Every `step_s` (1 s) of new audio the **whole** current utterance is re-decoded, so compute per
  partial grows with utterance length; `max_utterance_s` (25 s) keeps it under Whisper's 30 s window.
- This is how you make an *offline* model stream. Native streaming models (cache-aware FastConformer,
  Nemotron 3.5 ASR per its release coverage, Zipformer transducers) process each chunk once.

## 5. Concurrency and the per-model lock
```python
# src/modern_asr/serve/app.py
class BackendPool:
    def get(self, model):
        key = model or self.default_model
        with self._load_lock:
            if key not in self._backends:
                self._backends[key] = registry.load_backend(key)
                self._locks[key] = threading.Lock()
        return self._backends[key], self._locks[key]

    def transcribe(self, model, audio, language):
        backend, lock = self.get(model)
        with lock:
            return backend.transcribe(audio, language=language)
```
(abridged). Models are loaded lazily, once (the `_load_lock` stops two first requests from loading
the same model twice), and each has its own lock because most engines are not thread-safe.

**What the lock does to latency.** With service time $S$ per request and $N$ requests arriving
together, the $i$-th one finishes at $iS$. Mean latency is $\frac{N+1}{2}S$, p100 is $NS$, and
throughput stays $1/S$ no matter how many clients you add. The lab measures exactly this curve.
Adding threads does not help; three things do:
1. **Batching**: one forward pass for many requests (sections 6 and the lab's micro-batcher).
2. **Replicas**: more model copies (processes, GPUs), behind a load balancer.
3. **A faster model**: lecture 13.

## 6. Batching engines
| Kind | How it works | Where |
|---|---|---|
| Static micro-batching | wait up to $T$ ms or $B$ requests, run one batch, return all | the lab's `MicroBatcher`; Triton `dynamic_batching { max_queue_delay_microseconds: ... }` |
| Continuous (iteration-level) batching | requests join/leave the running batch at every decoding step; paged KV cache | vLLM (speech-LLMs such as Qwen3-ASR and Voxtral, and Whisper, with an OpenAI-compatible `/v1/audio/transcriptions`) |
| Streaming batching | many live streams share each chunk-level forward pass | NVIDIA Riva / NIM on Triton (Parakeet, Canary), sherpa-onnx streaming WebSocket servers (CPU fleets) |

Static batching has a tail-latency problem for autoregressive decoders: every request in a batch
waits for the **longest** transcript. Continuous batching (Orca; vLLM's PagedAttention) fixes it by
scheduling per token, which is why it dominates LLM and speech-LLM serving. For CTC/TDT models,
whose decoding is cheap and non-autoregressive or nearly so, static batching of the encoder is
already very efficient.

**Choosing the wait.** A micro-batcher adds up to $T$ of latency to buy throughput. Pick $T$ as a
small fraction of your latency budget (e.g. 10-20 ms for a 300 ms target) and measure p95 with real
traffic shapes.

## 7. The gateway: auth, rate limits, PII-safe logging
The course server is a teaching server: no auth, no limits. In production, put a gateway (an API
gateway, a reverse proxy, or middleware) in front of the model server:

- **Authentication**: API keys or OAuth tokens checked before any audio is decoded. Keys come from a
  secret store, are compared in constant time, and never appear in logs.
- **Rate limits and quotas**: per key, in requests/s *and* audio seconds/min (a 2-hour upload costs
  as much as 1,000 short ones). A token bucket is the usual algorithm: capacity $C$, refill $r$/s,
  each request spends one token (or its duration), `429` + `Retry-After` when empty.
- **Request limits**: maximum upload size and duration, timeouts, maximum concurrent streams per key.
- **PII-safe logging**: audio and transcripts are personal data. Log metadata only (method, path,
  status, latency, sizes, model, a request id); keep transcripts out of logs, traces and error
  messages; if you must sample content for quality review, do it in a separate, access-controlled,
  retention-limited store with user consent.
- **WebSockets need their own checks**: HTTP middleware does not see WebSocket connections in
  Starlette/FastAPI, so authenticate in the WebSocket handler (or at the proxy) and enforce a
  per-connection audio-seconds budget.
- **Observability**: counters and histograms (requests, audio seconds, RTFx, queue time, p50/p95
  latency), split by model and route, are enough to debug most incidents without any user content.

## 8. Docker and deployment
```dockerfile
# docker/Dockerfile (abridged)
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libsndfile1 ...
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy HF_HOME=/cache/hf
RUN uv venv && uv pip install --torch-backend=cpu torch \
    && uv pip install -e ".[hf,serve]"
ENV PATH="/app/.venv/bin:$PATH" MASR_MODEL=whisper-tiny
CMD ["sh", "-c", "masr serve --model $MASR_MODEL --host 0.0.0.0 --port 8000"]
```
- `ffmpeg` + `libsndfile1`: `load_audio` needs them for mp3/m4a/webm uploads.
- `--torch-backend=cpu` keeps the image small. For GPUs, start from an NVIDIA CUDA runtime image (or
  `vllm/vllm-openai` for speech-LLMs) and install the CUDA torch wheels, as the file's header says.
- `HF_HOME=/cache/hf`: mount a volume there so containers do not re-download weights on every start.
- `MASR_MODEL` selects the default model at run time; `--host 0.0.0.0` is needed inside a container.

```bash
docker build -f docker/Dockerfile -t modern-asr .
docker run -p 8000:8000 -v hf-cache:/cache/hf -e MASR_MODEL=whisper-tiny modern-asr
```

Deployment checklist: warm the model before marking the container ready (the first request
otherwise pays the load time; see the lab), expose `/health` to the orchestrator, run one model
server process per GPU, and use sticky routing for WebSocket sessions (a session's state lives in
one process).

## 9. Lab
The notebook [`notebooks/14_serving.ipynb`](../../notebooks/14_serving.ipynb)
(source: [`notebooks/py/14_serving.py`](../../notebooks/py/14_serving.py)), CPU-friendly:

1. **Audio.** 8 LibriSpeech test-clean + 2 FLEURS-vi utterances via `iter_dataset`, encoded to WAV.
   The first rows of the registry's LibriSpeech mirror are long (~30 s), so the load test uses a 5 s
   slice.
2. **App.** `create_app("whisper-tiny")` plus a metadata-only access-log middleware.
3. **REST via `TestClient`.** `json`, `text`, `verbose_json`, a Vietnamese request, a garbage upload
   (`400`). The first call includes model loading; later calls do not.
4. **WebSocket via `TestClient`.** 100 ms PCM16 chunks + 1 s of silence, then `stop`; prints partial
   and final events. A ~30 s utterance is cut by `max_utterance_s` (25 s) into two finals.
5. **Real server.** uvicorn in a background thread on a free localhost port; `httpx`, the `openai`
   SDK (`base_url=.../v1`) and an asyncio `websockets` client streaming in real time, printing lag.
6. **Concurrency.** 1, 4, 8 parallel clients: p50/p95 latency and requests/s (plot).
7. **Micro-batching.** 16 simultaneous requests through the lock vs through a `MicroBatcher`
   (≤ 8 requests, ≤ 20 ms wait) using one batched `generate`.
8. **Offline batch.** Sort by duration, batch, write JSONL.
9. **Gateway.** API-key check + token-bucket rate limit on a `dummy`-backend app: `401`, then
   `200 200 200 429 429`, then `200` after a refill.
10. **Shutdown.** `server.should_exit = True` and join the thread.

Expected: with the lock, p50 latency grows roughly linearly with the number of clients while
requests/s stays nearly flat; the micro-batcher cuts total wall time for 16 requests (by much more on
a GPU than on a CPU). Exact numbers vary with hardware; none are claimed here.

CLI equivalents:

```bash
masr serve -m whisper-tiny --port 8000
curl -F file=@talk.wav -F language=en -F response_format=verbose_json http://127.0.0.1:8000/v1/audio/transcriptions
masr stream-file talk.wav -l en          # real-time WebSocket client with lag per event
```

## 10. Common pitfalls
- **Blocking the event loop.** Calling a model directly inside an `async def` handler freezes every
  other request (including `/health`); use `run_in_threadpool` or a worker process.
- **"More threads" as a fix.** With one lock per model, threads only add queueing; measure req/s, not
  just latency.
- **Measuring cold starts.** The first request loads the model; warm up before load tests and before
  reporting readiness.
- **Wrong PCM format on the WebSocket.** Big-endian, 8 kHz or float32 bytes produce noise transcripts
  with no error; validate sample rate and format at the client.
- **Not reading after `stop`.** The server sends the remaining `final` events *then* closes; a client
  that closes first loses the last sentence.
- **Logging transcripts.** Debug logs that print `out.text` end up in log aggregators with long
  retention: a privacy incident waiting to happen.
- **Auth only in HTTP middleware.** WebSocket routes bypass it.
- **Unbounded uploads.** A single 3-hour file can hold the model lock for minutes; cap duration or
  route long files to the offline path.
- **Static batching with long tails.** One long transcript delays a whole batch; cap batch wait and
  size, or use continuous batching.
- **Exact-match agreement on punctuated text.** `LocalAgreement` compares words exactly, punctuation
  included. When a re-decode changes "Surrell," to "Surrell", the newest hypothesis no longer starts
  with the committed words and the whole hypothesis is shown as the unstable tail, so the partial
  text can repeat itself until the final arrives (the lab shows this with whisper-tiny). Compare
  normalized words, or strip punctuation from partials.

## 11. Exercises
1. ★ Load-test REST with 1, 8, 32 concurrent clients. Where does latency explode, and why?
   <details><summary>Hint</summary>Reuse the lab's `one_request`. Compare measured p50 with
   $\frac{N+1}{2}S$ where $S$ is the single-client latency.</details>
2. ★★ Replace the per-model lock with the lab's micro-batcher inside the REST endpoint (collect
   requests for 20 ms, batch them). Keep the `/v1/audio/transcriptions` contract unchanged and make
   `tests/test_serve.py` still pass.
   <details><summary>Hint</summary>Create the batcher per model in `BackendPool`; the endpoint awaits
   `asyncio.wrap_future(batcher.submit(audio))`. Batched decoding needs access to the HF model, so
   start with the `hf` backend only.</details>
3. ★★ Add API-key authentication to the WebSocket route (query parameter or `Sec-WebSocket-Protocol`
   header) and a per-connection limit on streamed audio seconds.
4. ★★ Make the partials robust to re-punctuation: let `LocalAgreement` compare words after
   `normalize_en`/`normalize_vi` while still displaying the model's original words. Verify that the
   repeated text seen in the lab disappears.
   <details><summary>Hint</summary>Keep two parallel lists per hypothesis (normalized keys for the
   prefix comparison, raw words for display), and add a unit test next to `tests/test_serve.py`.</details>
5. ★★ Add a Prometheus-style `/metrics` endpoint with request count, audio seconds and a latency
   histogram per model, without logging any content.
6. ★★★ Serve Whisper large-v3-turbo with vLLM's OpenAI-compatible server and with `masr serve`;
   run the same load test against both through the `remote` backend and compare p50/p95 latency and
   throughput at 1, 8, 32, 64 clients.
   <details><summary>Hint</summary>Same audio, same `language`, same client machine; report GPU,
   versions and batch settings next to the numbers.</details>

## 12. Check your understanding
1. Which metric matters most for an offline batch job, and which for live captions?
2. Ten requests with service time 0.5 s arrive at once at a server with one lock. What are the mean
   and the maximum latency, and the throughput?
3. Why does the WebSocket handler run `session.push` through `run_in_threadpool` *and* under the lock?
4. Why does static batching hurt tail latency for autoregressive decoders, and what fixes it?
5. Name three things a gateway should do that the course server does not.

<details><summary>Answers</summary>

1. Offline: throughput (RTFx, cost per audio hour). Live captions: latency (time to first partial and
   to final) and partial stability.
2. Finish times 0.5, 1.0, …, 5.0 s: mean $\frac{11}{2} \times 0.5 = 2.75$ s, max 5 s; throughput stays
   2 requests/s.
3. The thread pool keeps the event loop responsive while the blocking decode runs; the lock serializes
   access to the shared, non-thread-safe model, which other sessions and REST requests also use.
4. All requests in a static batch finish when the longest transcript finishes, so short requests wait
   for long ones. Continuous (iteration-level) batching lets requests join and leave at every step.
5. Any three of: authentication, rate limiting/quotas (incl. audio seconds), upload size/duration
   limits and timeouts, PII-safe logging, WebSocket auth, metrics.
</details>

## 13. Further reading
- ⭐ Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., Gonzalez, J. E., Zhang, H.,
  Stoica, I. (2023). *Efficient Memory Management for Large Language Model Serving with
  PagedAttention*. SOSP 2023. [arXiv:2309.06180](https://arxiv.org/abs/2309.06180)
- Yu, G.-I., Jeong, J. S., Kim, G.-W., Kim, S., Chun, B.-G. (2022). *Orca: A Distributed Serving
  System for Transformer-Based Generative Models*. OSDI 2022.
  https://www.usenix.org/conference/osdi22/presentation/yu
- Crankshaw, D., Wang, X., Zhou, G., Franklin, M. J., Gonzalez, J. E., Stoica, I. (2017). *Clipper: A
  Low-Latency Online Prediction Serving System*. NSDI 2017. [arXiv:1612.03079](https://arxiv.org/abs/1612.03079)
- ⭐ Macháček, D., Dabre, R., Bojar, O. (2023). *Turning Whisper into Real-Time Transcription System*.
  IJCNLP-AACL 2023 (demo). [arXiv:2307.14743](https://arxiv.org/abs/2307.14743)
- Dean, J., Barroso, L. A. (2013). *The Tail at Scale*. Communications of the ACM 56(2).
  [doi:10.1145/2408776.2408794](https://doi.org/10.1145/2408776.2408794)
- Docs: OpenAI speech-to-text API https://platform.openai.com/docs/api-reference/audio ·
  vLLM OpenAI-compatible server https://docs.vllm.ai/en/latest/serving/openai_compatible_server.html ·
  Triton dynamic batching https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/model_configuration.html ·
  sherpa-onnx https://github.com/k2-fsa/sherpa-onnx · FastAPI WebSockets https://fastapi.tiangolo.com/advanced/websockets/ ·
  uvicorn https://www.uvicorn.org/

## Vietnamese corner
- **Always pass `language=vi`** for Vietnamese traffic when you know it. Language identification on
  short or code-switched clips can pick a wrong language and return a translation-like or garbled
  transcript; forcing the language also saves a detection pass.
- **Unicode in responses.** FastAPI returns UTF-8 JSON; clients must not re-encode. If you write JSONL
  in batch jobs, use `ensure_ascii=False` (as `run_bench` does) so transcripts stay readable, and keep
  text in NFC so downstream search and diffing work.
- **Normalize at the edge, not in the model server.** Return the model's raw text; apply
  `normalize_vi` (for scoring) or ITN ("mười lăm tháng ba" → "15/3", for display) in a separate,
  versioned step so you can change the policy without redeploying models.
- **Mixed traffic.** If one endpoint serves Vietnamese and English, route by `language` to the best
  model for each (e.g. a Vietnamese fine-tune from lecture 12 and an English model); `model` is a
  form field precisely so a gateway can do this.

← [Lecture 13](../13_quantization/README.md) · [Course index](../README.md) · [Lecture 15](../15_edge/README.md) →
