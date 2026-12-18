"""Audio I/O: everything becomes mono float32 in [-1, 1] at a fixed sample rate (16 kHz by default).

Almost every modern ASR model (Whisper, Parakeet, Qwen3-ASR, Zipformer, ...) consumes 16 kHz mono.
Getting this step wrong (wrong rate, int16 not scaled, stereo not mixed) silently destroys WER, so
it lives in one place.
"""

from __future__ import annotations

import io
import shutil
import subprocess
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

DEFAULT_SR = 16_000

AudioSource = str | Path | bytes | bytearray


def resample(x: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Polyphase resampling (anti-aliased), e.g. 44.1k -> 16k = up 160 / down 441."""
    if orig_sr == target_sr:
        return x.astype(np.float32, copy=False)
    g = gcd(orig_sr, target_sr)
    return resample_poly(x, target_sr // g, orig_sr // g).astype(np.float32)


def ffmpeg_decode(source: AudioSource, sample_rate: int = DEFAULT_SR) -> np.ndarray:
    """Decode any container/codec ffmpeg understands (mp3, m4a, opus, video...) to mono float32."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not found; install it or pass WAV/FLAC audio")
    from_bytes = isinstance(source, bytes | bytearray)
    cmd = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
        "-i", "pipe:0" if from_bytes else str(source),
        "-f", "f32le", "-ac", "1", "-ar", str(sample_rate), "pipe:1",
    ]  # fmt: skip
    proc = subprocess.run(
        cmd, input=bytes(source) if from_bytes else None, capture_output=True, check=True
    )
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def load_audio(source: AudioSource, sample_rate: int = DEFAULT_SR) -> np.ndarray:
    """Load a file path or raw bytes into mono float32 at ``sample_rate``."""
    try:
        handle = io.BytesIO(bytes(source)) if isinstance(source, bytes | bytearray) else source
        data, sr = sf.read(handle, dtype="float32", always_2d=True)
    except Exception:  # libsndfile cannot read it (mp3 on old builds, m4a, webm...) -> ffmpeg
        return ffmpeg_decode(source, sample_rate)
    return resample(data.mean(axis=1), sr, sample_rate)


def pcm16_to_float(buf: bytes) -> np.ndarray:
    """Little-endian signed 16-bit PCM (what browsers/mics usually stream) -> float32."""
    return np.frombuffer(buf, dtype="<i2").astype(np.float32) / 32768.0


def float_to_pcm16(x: np.ndarray) -> bytes:
    return (np.clip(x, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


def to_wav_bytes(x: np.ndarray, sample_rate: int = DEFAULT_SR) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, x, sample_rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()
