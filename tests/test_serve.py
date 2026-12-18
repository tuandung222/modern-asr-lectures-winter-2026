import io

import numpy as np
import pytest
import soundfile as sf

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from modern_asr.audio.io import float_to_pcm16
from modern_asr.backends.engines import DummyTranscriber
from modern_asr.serve.app import create_app


@pytest.fixture
def client():
    app = create_app("dummy", preloaded={"dummy": DummyTranscriber(text="xin chào")})
    return TestClient(app)


def wav_bytes(seconds=1.0, sr=16000):
    buf = io.BytesIO()
    sf.write(buf, np.zeros(int(seconds * sr), np.float32), sr, format="WAV")
    return buf.getvalue()


def test_openai_compatible_transcription(client):
    r = client.post("/v1/audio/transcriptions", files={"file": ("a.wav", wav_bytes(), "audio/wav")})
    assert r.status_code == 200
    assert r.json() == {"text": "xin chào"}
    r = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("a.wav", wav_bytes())},
        data={"response_format": "verbose_json"},
    )
    assert r.json()["duration"] == pytest.approx(1.0)


def test_unknown_model_is_404(client):
    r = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("a.wav", wav_bytes())},
        data={"model": "no-such-model"},
    )
    assert r.status_code == 404


def test_websocket_stream(client):
    sr = 16000
    tone = 0.3 * np.sin(2 * np.pi * 200 * np.arange(sr) / sr)
    with client.websocket_connect("/v1/stream") as ws:
        ws.send_bytes(float_to_pcm16(tone.astype(np.float32)))
        ws.send_text('{"type": "stop"}')
        events = []
        while not events or events[-1]["type"] != "final":
            events.append(ws.receive_json())
    assert {e["type"] for e in events} <= {"partial", "final"}
    assert events[-1]["text"] == "xin chào"
