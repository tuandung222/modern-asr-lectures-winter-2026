"""One interface for every engine: audio (16 kHz mono float32) in, Transcript out.

The benchmark runner, the streaming session and the server only talk to this Protocol, so adding a
model means writing one small adapter (see .claude/skills/add-asr-model).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np


@dataclass
class Segment:
    start: float
    end: float
    text: str


@dataclass
class Transcript:
    text: str
    segments: list[Segment] = field(default_factory=list)
    language: str | None = None
    audio_seconds: float = 0.0
    compute_seconds: float = 0.0

    @property
    def rtfx(self) -> float:
        """Inverse real-time factor: seconds of audio processed per second of compute (higher = faster)."""
        return self.audio_seconds / self.compute_seconds if self.compute_seconds else float("inf")


@runtime_checkable
class Transcriber(Protocol):
    name: str
    sample_rate: int

    def transcribe(self, audio: np.ndarray, *, language: str | None = None) -> Transcript: ...


class BaseTranscriber:
    """Convenience base: subclasses implement ``_run`` and get timing for free."""

    name = "base"
    sample_rate = 16_000

    def __init__(self, model_id: str = "", **options: Any) -> None:
        self.model_id = model_id
        self.options = options

    def _run(self, audio: np.ndarray, language: str | None) -> Transcript:
        raise NotImplementedError

    def transcribe(self, audio: np.ndarray, *, language: str | None = None) -> Transcript:
        audio = np.ascontiguousarray(audio, dtype=np.float32)
        t0 = time.perf_counter()
        out = self._run(audio, language)
        out.compute_seconds = time.perf_counter() - t0
        out.audio_seconds = audio.size / self.sample_rate
        return out


def pick_device(preferred: str | None = None) -> str:
    if preferred:
        return preferred
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"
