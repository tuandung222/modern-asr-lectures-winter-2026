"""LocalAgreement-n (Macháček et al., 2023, "Turning Whisper into Real-Time Transcription System").

Re-decode a growing audio buffer every step; a word becomes *committed* (shown to the user as
stable) once the last n hypotheses agree on it as a common prefix. Committed words are never
retracted; the rest of the newest hypothesis is the *partial* (may still change).

This turns ANY offline model into a streaming one, at the cost of re-computation and latency of
roughly n x step. Native streaming models (cache-aware FastConformer, streaming Zipformer,
Kyutai delayed-streams, Voxtral Realtime) avoid both: see course/09.
"""

from __future__ import annotations

from collections import deque


def common_prefix(seqs: list[list[str]]) -> list[str]:
    out: list[str] = []
    for column in zip(*seqs, strict=False):
        if all(w == column[0] for w in column):
            out.append(column[0])
        else:
            break
    return out


class LocalAgreement:
    def __init__(self, n: int = 2) -> None:
        if n < 1:
            raise ValueError("n must be >= 1")
        self.n = n
        self.history: deque[list[str]] = deque(maxlen=n)
        self.committed: list[str] = []

    def update(self, hypothesis: list[str]) -> list[str]:
        """Feed the newest full-buffer hypothesis (as words). Returns the newly committed words."""
        self.history.append(hypothesis)
        if len(self.history) < self.n:
            return []
        agreed = common_prefix(list(self.history))
        k = len(self.committed)
        if len(agreed) > k and agreed[:k] == self.committed:
            new = agreed[k:]
            self.committed = agreed
            return new
        return []

    def partial(self) -> list[str]:
        """Uncommitted tail of the newest hypothesis."""
        if not self.history:
            return []
        latest = self.history[-1]
        k = len(self.committed)
        return latest[k:] if latest[:k] == self.committed else latest

    def reset(self) -> None:
        self.history.clear()
        self.committed = []
