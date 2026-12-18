"""A deliberately simple energy VAD + endpointer.

Good enough to segment clean speech and to teach the concepts (frame-level speech/non-speech
decisions, hangover, endpoint = enough trailing silence after speech). For real audio use a neural
VAD (Silero VAD, TEN VAD, NeMo MarbleNet) and, for voice agents, a semantic turn detector.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def frame_db(frame: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(np.square(frame), dtype=np.float64))) if frame.size else 0.0
    return 20.0 * np.log10(max(rms, 1e-10))


@dataclass
class EnergyVAD:
    sample_rate: int = 16_000
    frame_ms: int = 30
    threshold_db: float = -40.0  # dBFS; speech is usually -30..-10 dBFS, room noise < -50

    @property
    def frame_len(self) -> int:
        return self.sample_rate * self.frame_ms // 1000

    def speech_frames(self, audio: np.ndarray) -> np.ndarray:
        n = audio.size // self.frame_len
        if n == 0:
            return np.zeros(0, dtype=bool)
        frames = audio[: n * self.frame_len].reshape(n, self.frame_len)
        rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
        return 20.0 * np.log10(np.maximum(rms, 1e-10)) > self.threshold_db


class Endpointer:
    """Tracks speech/silence across pushed chunks. ``endpoint`` is True after speech followed by
    ``min_silence_s`` of silence (the utterance is over)."""

    def __init__(self, vad: EnergyVAD | None = None, min_silence_s: float = 0.6) -> None:
        self.vad = vad or EnergyVAD()
        self.min_silence_s = min_silence_s
        self._rest = np.zeros(0, dtype=np.float32)
        self.reset()

    def reset(self) -> None:
        self.had_speech = False
        self.trailing_silence_s = 0.0

    def push(self, chunk: np.ndarray) -> bool:
        audio = np.concatenate([self._rest, chunk])
        flags = self.vad.speech_frames(audio)
        self._rest = audio[flags.size * self.vad.frame_len :]
        frame_s = self.vad.frame_ms / 1000
        for is_speech in flags:
            if is_speech:
                self.had_speech = True
                self.trailing_silence_s = 0.0
            else:
                self.trailing_silence_s += frame_s
        return self.endpoint

    @property
    def endpoint(self) -> bool:
        return self.had_speech and self.trailing_silence_s >= self.min_silence_s
