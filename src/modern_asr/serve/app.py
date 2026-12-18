"""Online serving: OpenAI-compatible REST + WebSocket streaming, for any registered backend.

    masr serve --model whisper-large-v3-turbo --port 8000

REST   POST /v1/audio/transcriptions   multipart: file, model?, language?, response_format?
       (same shape as OpenAI's API, so the official `openai` SDK and our `remote` backend work)
WS     /v1/stream?model=...&language=...
       client -> server: binary frames of 16 kHz mono PCM16 (little-endian), any size;
                         text frame {"type": "stop"} to finish
       server -> client: JSON StreamEvent {"type": "partial"|"final", "text", "committed", ...}
GET    /health, /v1/models

Backends are loaded lazily and cached; each has a lock because most engines are not thread-safe.
For high-throughput production use a batching engine (vLLM, Triton, NeMo/Riva) behind this API.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import os
import threading

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import PlainTextResponse

from modern_asr import registry
from modern_asr.audio.io import load_audio, pcm16_to_float
from modern_asr.backends.base import Transcriber
from modern_asr.streaming.session import StreamingSession


class BackendPool:
    def __init__(self, default_model: str, preloaded: dict[str, Transcriber] | None = None):
        self.default_model = default_model
        self._backends: dict[str, Transcriber] = dict(preloaded or {})
        self._locks: dict[str, threading.Lock] = {k: threading.Lock() for k in self._backends}
        self._load_lock = threading.Lock()

    def get(self, model: str | None) -> tuple[Transcriber, threading.Lock]:
        key = model or self.default_model
        with self._load_lock:
            if key not in self._backends:
                try:
                    self._backends[key] = registry.load_backend(key)
                except KeyError as e:
                    raise HTTPException(404, str(e)) from e
                self._locks[key] = threading.Lock()
        return self._backends[key], self._locks[key]

    def transcribe(self, model, audio, language):
        backend, lock = self.get(model)
        with lock:
            return backend.transcribe(audio, language=language)


def create_app(
    default_model: str | None = None, preloaded: dict[str, Transcriber] | None = None
) -> FastAPI:
    pool = BackendPool(default_model or os.environ.get("MASR_MODEL", "whisper-tiny"), preloaded)
    app = FastAPI(title="modern-asr", version="0.1.0")
    app.state.pool = pool

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "default_model": pool.default_model}

    @app.get("/v1/models")
    def list_models() -> dict:
        return {"object": "list", "data": [{"id": k, "object": "model"} for k in registry.models()]}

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
        if response_format == "verbose_json":
            return {
                "text": out.text,
                "language": out.language,
                "duration": out.audio_seconds,
                "segments": [
                    {"id": i, "start": s.start, "end": s.end, "text": s.text}
                    for i, s in enumerate(out.segments)
                ],
            }
        return {"text": out.text}

    @app.websocket("/v1/stream")
    async def stream(ws: WebSocket, model: str | None = None, language: str | None = None):
        await ws.accept()
        try:
            backend, lock = await run_in_threadpool(pool.get, model)
        except HTTPException as e:
            await ws.close(code=1008, reason=str(e.detail))
            return

        session = StreamingSession(backend, language=language)

        def push(samples):
            with lock:
                return session.push(samples)

        def flush():
            with lock:
                return session.flush()

        try:
            while True:
                msg = await ws.receive()
                if msg.get("type") == "websocket.disconnect":
                    return
                if msg.get("bytes") is not None:
                    events = await run_in_threadpool(push, pcm16_to_float(msg["bytes"]))
                elif msg.get("text") is not None and json.loads(msg["text"]).get("type") == "stop":
                    for ev in await run_in_threadpool(flush):
                        await ws.send_json(dataclasses.asdict(ev))
                    await ws.close()
                    return
                else:
                    continue
                for ev in events:
                    await ws.send_json(dataclasses.asdict(ev))
                await asyncio.sleep(0)
        except WebSocketDisconnect:
            return

    return app
