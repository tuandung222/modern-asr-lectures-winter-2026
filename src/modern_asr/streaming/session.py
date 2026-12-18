"""Backend-agnostic streaming session: VAD endpointing + periodic re-decoding + LocalAgreement.

    session = StreamingSession(load_backend("whisper-large-v3-turbo"), language="vi")
    for chunk in mic_chunks():            # any size, 16 kHz float32
        for ev in session.push(chunk):    # StreamEvent(type="partial"|"final", ...)
            print(ev)
    session.flush()

Events:
  partial: committed text of the current utterance + its unstable tail (UI shows tail in grey)
  final:   the utterance ended (endpoint or max length); text is the last full hypothesis
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from modern_asr.backends.base import Transcriber
from modern_asr.streaming.local_agreement import LocalAgreement
from modern_asr.streaming.vad import Endpointer, EnergyVAD


@dataclass
class StreamEvent:
    type: Literal["partial", "final"]
    text: str
    committed: str = ""
    unstable: str = ""
    utterance: int = 0
    audio_end_s: float = 0.0  # stream time at which this event was produced


@dataclass
class StreamingConfig:
    step_s: float = 1.0  # re-decode cadence (latency/compute trade-off)
    agreement_n: int = 2
    endpoint_silence_s: float = 0.6
    max_utterance_s: float = 25.0  # stay under Whisper's 30 s window
    vad_threshold_db: float = -40.0


@dataclass
class StreamingSession:
    backend: Transcriber
    language: str | None = None
    config: StreamingConfig = field(default_factory=StreamingConfig)

    def __post_init__(self) -> None:
        sr = self.backend.sample_rate
        self.sr = sr
        self.endpointer = Endpointer(
            EnergyVAD(sr, threshold_db=self.config.vad_threshold_db), self.config.endpoint_silence_s
        )
        self.agreement = LocalAgreement(self.config.agreement_n)
        self.buffer = np.zeros(0, dtype=np.float32)
        self.since_decode = 0
        self.total_samples = 0
        self.utterance = 0
        self.last_words: list[str] = []

    @property
    def now_s(self) -> float:
        return self.total_samples / self.sr

    def _decode(self) -> list[str]:
        self.since_decode = 0
        out = self.backend.transcribe(self.buffer, language=self.language)
        self.last_words = out.text.split()
        return self.last_words

    def _final(self) -> list[StreamEvent]:
        words = self._decode() if self.since_decode or not self.last_words else self.last_words
        events = []
        if words:
            text = " ".join(words)
            events.append(
                StreamEvent(
                    "final", text, committed=text, utterance=self.utterance, audio_end_s=self.now_s
                )
            )
        self.utterance += 1
        self.buffer = np.zeros(0, dtype=np.float32)
        self.agreement.reset()
        self.endpointer.reset()
        self.last_words = []
        self.since_decode = 0
        return events

    def push(self, chunk: np.ndarray) -> list[StreamEvent]:
        chunk = np.asarray(chunk, dtype=np.float32)
        self.buffer = np.concatenate([self.buffer, chunk])
        self.since_decode += chunk.size
        self.total_samples += chunk.size
        endpoint = self.endpointer.push(chunk)

        if not self.endpointer.had_speech:  # only silence so far: keep a short pre-roll, no compute
            keep = int(0.3 * self.sr)
            self.buffer = self.buffer[-keep:]
            self.since_decode = 0
            return []
        if endpoint or self.buffer.size >= self.config.max_utterance_s * self.sr:
            return self._final()
        if self.since_decode >= self.config.step_s * self.sr:
            self.agreement.update(self._decode())
            committed = " ".join(self.agreement.committed)
            unstable = " ".join(self.agreement.partial())
            text = f"{committed} {unstable}".strip()
            return [StreamEvent("partial", text, committed, unstable, self.utterance, self.now_s)]
        return []

    def flush(self) -> list[StreamEvent]:
        """End of stream: finalize whatever speech is buffered."""
        if self.endpointer.had_speech and self.buffer.size:
            return self._final()
        return []
