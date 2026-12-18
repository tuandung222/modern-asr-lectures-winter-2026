"""ToneSpeech: a synthetic "language" where each symbol is a short tone at its own pitch.

Why: you can train a real CTC model end-to-end on a laptop CPU in ~1 minute, with zero downloads,
and watch alignment-free learning happen (no frame labels are ever given, only the symbol sequence).
Durations, gaps, loudness and noise are random, so the model must learn *where* symbols are.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from modern_asr.audio.features import log_mel

ALPHABET = "abcdefgh"  # id 0 is the CTC blank, symbols are 1..len(ALPHABET)


@dataclass
class ToneSpeech:
    sample_rate: int = 16_000
    min_len: int = 2
    max_len: int = 6
    base_hz: float = 300.0
    step_hz: float = 180.0
    seed: int = 0

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)

    @property
    def vocab_size(self) -> int:
        return len(ALPHABET) + 1

    def render(self, symbols: list[int]) -> np.ndarray:
        sr, rng = self.sample_rate, self.rng
        parts = [np.zeros(int(sr * rng.uniform(0.05, 0.2)), dtype=np.float32)]
        for s in symbols:
            dur = rng.uniform(0.08, 0.2)
            t = np.arange(int(sr * dur)) / sr
            f = self.base_hz + self.step_hz * (s - 1)
            env = np.hanning(t.size)
            parts.append(
                (rng.uniform(0.2, 0.9) * env * np.sin(2 * np.pi * f * t)).astype(np.float32)
            )
            parts.append(np.zeros(int(sr * rng.uniform(0.03, 0.12)), dtype=np.float32))
        wave = np.concatenate(parts)
        return wave + rng.normal(0, 0.01, wave.size).astype(np.float32)

    def sample(self) -> tuple[np.ndarray, list[int]]:
        n = int(self.rng.integers(self.min_len, self.max_len + 1))
        symbols = self.rng.integers(1, len(ALPHABET) + 1, n).tolist()
        return self.render(symbols), symbols

    def batch(self, size: int, n_mels: int = 40) -> dict[str, torch.Tensor]:
        feats, targets = [], []
        for _ in range(size):
            wave, sym = self.sample()
            f = log_mel(torch.from_numpy(wave), self.sample_rate, n_mels=n_mels).T  # (T, n_mels)
            feats.append((f - f.mean(0)) / (f.std(0) + 1e-5))  # per-utterance CMVN
            targets.append(torch.tensor(sym))
        lengths = torch.tensor([f.shape[0] for f in feats])
        return {
            "feats": torch.nn.utils.rnn.pad_sequence(feats, batch_first=True),
            "lengths": lengths,
            "targets": torch.nn.utils.rnn.pad_sequence(targets, batch_first=True),
            "target_lengths": torch.tensor([len(t) for t in targets]),
        }


def ids_to_text(ids: list[int]) -> str:
    return "".join(ALPHABET[i - 1] for i in ids)
